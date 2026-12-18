/* CIM-15: bounded, dependency-free C11 planner; immutable dense tensor IDs. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_KEYS 1024u
#define MAX_REQUESTS 8192u
#define MAX_SIZE (UINT64_C(1) << 40)
#define NONE UINT32_MAX

enum { DROP = 0, ORDER = 1, CAP = 2, HIT = 3, LOAD = 4, BYPASS = 5 };
enum { ACTUAL_LRU = 0, FALLBACK = 1, PROTECTED = 2 };

typedef struct {
    uint32_t prev[MAX_KEYS], next[MAX_KEYS], head, tail;
    uint8_t present[MAX_KEYS];
    uint64_t used, cost;
} State;

typedef struct { uint32_t key, score; uint64_t size; } Rank;
typedef struct { uint32_t *kind; uint64_t *arg; uint32_t count, limit; } Ops;

static int rank_cmp(const void *a, const void *b) {
    const Rank *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    if (x->size != y->size) return x->size > y->size ? -1 : 1;
    return (x->key > y->key) - (x->key < y->key);
}

static void init(State *s) {
    memset(s, 0, sizeof(*s));
    s->head = s->tail = NONE;
}

static void remove_key(State *s, uint32_t k, const uint64_t *sizes) {
    uint32_t p = s->prev[k], q = s->next[k];
    if (p == NONE) s->head = q; else s->next[p] = q;
    if (q == NONE) s->tail = p; else s->prev[q] = p;
    s->present[k] = 0;
    s->used -= sizes[k];
}

static void append(State *s, uint32_t k, const uint64_t *sizes) {
    s->prev[k] = s->tail;
    s->next[k] = NONE;
    if (s->tail == NONE) s->head = k; else s->next[s->tail] = k;
    s->tail = k;
    s->present[k] = 1;
    s->used += sizes[k];
}

static int emit(Ops *o, uint32_t kind, uint64_t arg) {
    if (!o) return 0;
    if (o->count >= o->limit) return -1;
    o->kind[o->count] = kind;
    o->arg[o->count++] = arg;
    return 0;
}

static int drop(State *s, uint32_t k, const uint64_t *sizes, Ops *o) {
    remove_key(s, k, sizes);
    return emit(o, DROP, k);
}

static int transition(State *s, uint32_t candidate, const uint64_t *sizes,
                      const uint8_t *pins, const uint8_t *old_ref,
                      const uint32_t *ref_order, uint32_t ref_len,
                      uint64_t cap, const uint32_t *req, uint32_t nr, Ops *o) {
    if (candidate != ACTUAL_LRU) {
        const uint8_t *keep = candidate == FALLBACK ? old_ref : pins;
        for (uint32_t k = s->head; k != NONE;) {
            uint32_t next = s->next[k];
            if (!keep[k] && drop(s, k, sizes, o)) return -1;
            k = next;
        }
    }
    if (candidate == FALLBACK) {
        init(s);
        for (uint32_t i = 0; i < ref_len; ++i) append(s, ref_order[i], sizes);
        if (emit(o, ORDER, 0)) return -1;
    }
    while (s->used > cap) if (drop(s, s->head, sizes, o)) return -1;
    if (emit(o, CAP, cap)) return -1;
    for (uint32_t i = 0; i < nr; ++i) {
        uint32_t k = req[i];
        uint64_t n = sizes[k];
        if (s->present[k]) {
            remove_key(s, k, sizes);
            append(s, k, sizes);
            if (emit(o, HIT, k)) return -1;
        } else {
            s->cost += n;
            if (n > cap || (candidate == PROTECTED && !pins[k])) {
                if (emit(o, BYPASS, k)) return -1;
                continue;
            }
            while (s->used > cap - n) if (drop(s, s->head, sizes, o)) return -1;
            append(s, k, sizes);
            if (emit(o, LOAD, k)) return -1;
        }
    }
    return 0;
}

/* Arrays are caller-owned. Zero is success; 1 invalid input, 2 no plan, 3 output too small. */
int cim15_choose(uint32_t n, const uint64_t *sizes, const uint32_t *scores,
                 const uint32_t *start, uint32_t ns, uint64_t old_cap, uint64_t cap,
                 const uint32_t *req, uint32_t nr, const uint32_t *ref_old, uint32_t no,
                 const uint32_t *ref_end, uint32_t ne, uint64_t remaining,
                 uint32_t *out_kind, uint64_t *out_arg, uint32_t op_limit,
                 uint32_t *out_end, uint32_t end_limit, uint64_t *result) {
    if (!n || n > MAX_KEYS || nr > MAX_REQUESTS || ns > n || no > n || ne > n ||
        old_cap > MAX_SIZE || cap > MAX_SIZE || end_limit < n) return 1;
    State initial, s;
    init(&initial);
    uint8_t old_ref[MAX_KEYS] = {0}, end_ref[MAX_KEYS] = {0}, pins[MAX_KEYS] = {0};
    Rank rank[MAX_KEYS];
    uint32_t count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!sizes[i] || sizes[i] > MAX_SIZE || scores[i] > 9u * MAX_REQUESTS) return 1;
        if (scores[i]) rank[count++] = (Rank){i, scores[i], sizes[i]};
    }
    for (uint32_t i = 0; i < ns; ++i) {
        uint32_t k = start[i];
        if (k >= n || initial.present[k]) return 1;
        append(&initial, k, sizes);
    }
    if (initial.used > old_cap) return 1;
    for (uint32_t i = 0; i < no; ++i) {
        uint32_t k = ref_old[i];
        if (k >= n || old_ref[k] || !initial.present[k]) return 1;
        old_ref[k] = 1;
    }
    uint64_t spare = cap;
    for (uint32_t i = 0; i < ne; ++i) {
        uint32_t k = ref_end[i];
        if (k >= n || end_ref[k] || sizes[k] > spare) return 1;
        end_ref[k] = pins[k] = 1;
        spare -= sizes[k];
    }
    for (uint32_t i = 0; i < nr; ++i) if (req[i] >= n) return 1;
    qsort(rank, count, sizeof(*rank), rank_cmp);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t k = rank[i].key;
        if (!pins[k] && sizes[k] <= spare) { pins[k] = 1; spare -= sizes[k]; }
    }
    uint32_t best = NONE;
    uint64_t best_cost = UINT64_MAX, best_used = 0;
    /* Numeric candidate order is exactly Python's lexicographic name tie-break. */
    for (uint32_t arm = ACTUAL_LRU; arm <= PROTECTED; ++arm) {
        s = initial;
        if (transition(&s, arm, sizes, pins, old_ref, ref_old, no, cap, req, nr, NULL)) return 3;
        if (s.cost > remaining) continue;
        int covers = 1;
        for (uint32_t i = 0; i < ne; ++i) if (!s.present[ref_end[i]]) covers = 0;
        if (!covers) continue;
        if (s.cost < best_cost || (s.cost == best_cost && s.used > best_used)) {
            best = arm; best_cost = s.cost; best_used = s.used;
        }
    }
    if (best == NONE) return 2;
    s = initial;
    Ops ops = {out_kind, out_arg, 0, op_limit};
    if (transition(&s, best, sizes, pins, old_ref, ref_old, no, cap, req, nr, &ops)) return 3;
    uint32_t end_n = 0;
    for (uint32_t k = s.head; k != NONE; k = s.next[k]) {
        if (end_n >= end_limit) return 3;
        out_end[end_n++] = k;
    }
    result[0] = best;
    result[1] = s.cost;
    result[2] = ops.count;
    result[3] = end_n;
    return 0;
}
