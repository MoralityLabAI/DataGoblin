#ifndef DG_DYNAMIC256_PROTOCOL_HH
#define DG_DYNAMIC256_PROTOCOL_HH
#include "session256.h"
#include <cstdint>

namespace dg_dynamic {
enum Kind : uint32_t { begin = 1, round = 2, end = 3, ack = 4, dots = 5 };
struct Tag { uint64_t epoch, request; uint32_t step, shard; Kind kind; };
inline bool equal(const Tag &a, const Tag &b) {
    return a.epoch == b.epoch && a.request == b.request && a.step == b.step &&
           a.shard == b.shard && a.kind == b.kind;
}
/* Abstract synchronous message protocol. Tags are fields, not a wire ABI. */
struct Worker {
    int8_t weights[DG_S_SHARD_WEIGHT] = {};
    uint64_t epoch = 0, last = 0;
    uint32_t shard = 0, step = 0;
    bool busy = false;
    bool load(uint64_t e, uint32_t s, const int8_t *rowmajor) {
        if (busy || !rowmajor || !e || epoch == UINT64_MAX || e != epoch + 1 || s >= DG_S_SHARDS)
            return false;
        if (epoch && shard != s) return false;
        for (int r = 0; r < DG_S_ROWS; r += DG_S_LANES)
            for (int j = 0; j < DG_S_N; ++j)
                for (int l = 0; l < DG_S_LANES; ++l)
                    weights[r*DG_S_N+j*DG_S_LANES+l] = rowmajor[(s*DG_S_ROWS+r+l)*DG_S_N+j];
        epoch = e; shard = s; last = 0; step = 0;
        return true;
    }
    bool accept(const Tag &t, const int32_t *state, int32_t *result, Tag &reply) {
        if (!epoch || t.epoch != epoch || t.shard != shard || !t.request) return false;
        if (t.kind == begin) {
            if (busy || last == UINT64_MAX || t.request != last+1 || t.step) return false;
            last = t.request; step = 0; busy = true;
        } else {
            if (!busy || t.request != last) return false;
            if (t.kind == round) {
                if (step >= DG_S_ROUNDS || t.step != step+1 || !state || !result || state[DG_S_N] != 1)
                    return false;
                for (int i=0;i<DG_S_N;++i) if (state[i] < -32768 || state[i] > 32767) return false;
                dg_row256(weights,state,result);
                ++step;
            } else if (t.kind == end) {
                if (!step || t.step != step) return false;
                busy = false;
            } else return false;
        }
        reply = {epoch,last,step,shard,t.kind == round ? dots : ack};
        return true;
    }
};
}
#endif
