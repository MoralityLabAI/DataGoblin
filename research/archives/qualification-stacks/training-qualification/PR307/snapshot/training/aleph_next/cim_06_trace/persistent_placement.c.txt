/* CIM-18: persistent schedule descriptors and transactional history.
 * Reuse the exact CIM-15 planner and transition primitives in this translation unit.
 */
#include "compiled_placement.c"

#define MAX_SCHEDULES 64u
#define HISTORY 8u

typedef struct {
    uint32_t *req, nr, counts[MAX_KEYS];
} Descriptor;

typedef struct {
    uint32_t n, registered, history_len, cursor, ring[HISTORY];
    uint32_t pending_id, rolling[MAX_KEYS];
    uint64_t sizes[MAX_KEYS], ticket, pending, committed;
    Descriptor schedules[MAX_SCHEDULES];
} Context;

Context *cim18_create(uint32_t n, const uint64_t *sizes) {
    if (!sizes || !n || n > MAX_KEYS) return NULL;
    for (uint32_t k = 0; k < n; ++k)
        if (!sizes[k] || sizes[k] > MAX_SIZE) return NULL;
    Context *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->n = n;
    memcpy(c->sizes, sizes, n * sizeof(*sizes));
    return c;
}

void cim18_free(Context *c) {
    if (!c) return;
    for (uint32_t i = 0; i < c->registered; ++i) free(c->schedules[i].req);
    free(c);
}

/* Registration is immutable. The caller may reuse or release its input array. */
int cim18_register(Context *c, const uint32_t *req, uint32_t nr, uint32_t *id) {
    if (!c || c->pending || nr > MAX_REQUESTS || (nr && !req) || !id) return 1;
    for (uint32_t i = 0; i < nr; ++i) if (req[i] >= c->n) return 1;
    for (uint32_t i = 0; i < c->registered; ++i) {
        Descriptor *d = &c->schedules[i];
        if (d->nr == nr && (!nr || !memcmp(d->req, req, nr * sizeof(*req)))) {
            *id = i;
            return 0;
        }
    }
    if (c->registered == MAX_SCHEDULES) return 4;
    uint32_t *copy = nr ? malloc(nr * sizeof(*copy)) : NULL;
    if (nr && !copy) return 4;
    Descriptor *d = &c->schedules[c->registered];
    d->req = copy;
    d->nr = nr;
    if (nr) memcpy(copy, req, nr * sizeof(*req));
    for (uint32_t i = 0; i < nr; ++i) ++d->counts[req[i]];
    *id = c->registered++;
    return 0;
}

/* Return 1 only for the exact all-hit winner; otherwise use the old validator/chooser. */
static int all_hit(Context *c, Descriptor *d, const uint32_t *start, uint32_t ns,
                   uint64_t old_cap, uint64_t cap, const uint32_t *ro, uint32_t no,
                   const uint32_t *re, uint32_t ne, State *s) {
    if (ns > c->n || no > c->n || ne > c->n || old_cap > MAX_SIZE || cap > MAX_SIZE) return 0;
    init(s);
    uint8_t seen[MAX_KEYS] = {0};
    for (uint32_t i = 0; i < ns; ++i) {
        uint32_t k = start[i];
        if (k >= c->n || s->present[k]) return 0;
        append(s, k, c->sizes);
    }
    if (s->used > old_cap || s->used > cap) return 0;
    for (uint32_t i = 0; i < no; ++i) {
        uint32_t k = ro[i];
        if (k >= c->n || seen[k] || !s->present[k]) return 0;
        seen[k] = 1;
    }
    memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0; i < ne; ++i) {
        uint32_t k = re[i];
        if (k >= c->n || seen[k] || !s->present[k]) return 0;
        seen[k] = 1;
    }
    for (uint32_t i = 0; i < d->nr; ++i) if (!s->present[d->req[i]]) return 0;
    return 1;
}

/* Result: arm, cost, op_count, end_count, shortcut flag, unique pending ticket.
 * No committed state advances until finish(ticket, 1). */
int cim18_prepare(Context *c, uint32_t id, const uint32_t *start, uint32_t ns,
                  uint64_t old_cap, uint64_t cap, const uint32_t *ro, uint32_t no,
                  const uint32_t *re, uint32_t ne, uint64_t remaining,
                  uint32_t *out_kind, uint64_t *out_arg, uint32_t op_limit,
                  uint32_t *out_end, uint32_t end_limit, uint64_t *result) {
    if (!c || c->pending || id >= c->registered || c->ticket == UINT64_MAX ||
        end_limit < c->n || (ns && !start) || (no && !ro) || (ne && !re) ||
        !out_kind || !out_arg || !out_end || !result) return 1;
    Descriptor *d = &c->schedules[id];
    State s;
    uint32_t shortcut = 0;
    if (all_hit(c, d, start, ns, old_cap, cap, ro, no, re, ne, &s)) {
        Ops ops = {out_kind, out_arg, 0, op_limit};
        if (transition(&s, ACTUAL_LRU, c->sizes, NULL, NULL, ro, no, cap, d->req, d->nr, &ops)) return 3;
        uint32_t en = 0;
        for (uint32_t k = s.head; k != NONE; k = s.next[k]) out_end[en++] = k;
        result[0] = ACTUAL_LRU; result[1] = 0; result[2] = ops.count; result[3] = en;
        shortcut = 1;
    } else {
        uint32_t scores[MAX_KEYS];
        for (uint32_t k = 0; k < c->n; ++k) scores[k] = c->rolling[k] + d->counts[k];
        int status = cim15_choose(c->n, c->sizes, scores, start, ns, old_cap, cap,
                                 d->req, d->nr, ro, no, re, ne, remaining,
                                 out_kind, out_arg, op_limit, out_end, end_limit, result);
        if (status) return status;
    }
    c->pending_id = id;
    c->pending = ++c->ticket;
    result[4] = shortcut;
    result[5] = c->pending;
    return 0;
}

/* Wrong/stale ticket is side-effect free. Abort leaves all committed counts intact. */
int cim18_finish(Context *c, uint64_t ticket, uint32_t commit) {
    if (!c || !ticket || ticket != c->pending || commit > 1) return 1;
    if (commit) {
        if (c->history_len == HISTORY) {
            Descriptor *old = &c->schedules[c->ring[c->cursor]];
            for (uint32_t k = 0; k < c->n; ++k) c->rolling[k] -= old->counts[k];
        } else ++c->history_len;
        Descriptor *d = &c->schedules[c->pending_id];
        for (uint32_t k = 0; k < c->n; ++k) c->rolling[k] += d->counts[k];
        c->ring[c->cursor] = c->pending_id;
        c->cursor = (c->cursor + 1) % HISTORY;
        ++c->committed;
    }
    c->pending = 0;
    return 0;
}

/* Audit-only snapshot; no state mutation. */
int cim18_snapshot(Context *c, uint32_t *counts, uint32_t n, uint64_t *out) {
    if (!c || !counts || n != c->n || !out) return 1;
    memcpy(counts, c->rolling, n * sizeof(*counts));
    out[0] = c->committed; out[1] = c->registered; out[2] = c->pending; out[3] = c->history_len;
    return 0;
}
