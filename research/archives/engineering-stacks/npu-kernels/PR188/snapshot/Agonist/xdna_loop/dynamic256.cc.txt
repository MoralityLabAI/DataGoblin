#include "dynamic256.h"
#include "dynamic256_protocol.hh"
#include <cerrno>
#include <cstring>
#include <new>

struct dg_dyn {
    dg_dynamic::Worker workers[DG_S_SHARDS];
    uint64_t epoch = 0, request = 0;
    bool poisoned = false;
};
extern "C" struct dg_dyn *dg_dyn_create(void) { return new(std::nothrow) dg_dyn; }
extern "C" void dg_dyn_free(struct dg_dyn *c) { delete c; }
extern "C" int dg_dyn_load(struct dg_dyn *c, const int8_t *w) {
    if (!c || !w) return -EINVAL;
    if (c->poisoned) return -EPROTO;
    if (c->epoch == UINT64_MAX) return -EOVERFLOW;
    for (unsigned s=0;s<DG_S_SHARDS;++s) {
        if (!c->workers[s].load(c->epoch+1,s,w)) { c->poisoned=true; return -EPROTO; }
    }
    ++c->epoch; c->request=0;
    return 0;
}
namespace {
using namespace dg_dynamic;
bool exchange(dg_dyn *c, Kind k, unsigned step, const int32_t *state, int32_t (&d)[DG_S_SHARDS][DG_S_ROWS]) {
    for (unsigned s=0;s<DG_S_SHARDS;++s) {
        Tag t{c->epoch,c->request,step,s,k}, reply{};
        Tag expect{c->epoch,c->request,step,s,k==round?dots:ack};
        if (!c->workers[s].accept(t,state,d[s],reply) || !equal(reply,expect)) {
            c->poisoned=true; return false;
        }
    }
    return true;
}
}
extern "C" int dg_dyn_run(struct dg_dyn *c, const int32_t *p, int32_t *out, struct dg_dyn_stats *stats) {
    using namespace dg_dynamic;
    if (!c || !p || !out || !stats || p==out) return -EINVAL;
    if (c->poisoned) return -EPROTO;
    if (!c->epoch) return -ENODEV;
    const int lo=p[256], hi=p[257], tol=p[258];
    if (lo<1 || hi<lo || hi>DG_S_ROUNDS || tol<0 || tol>65535) return -EINVAL;
    for (int i=0;i<DG_S_N;++i) if (p[i]<-32768 || p[i]>32767) return -EINVAL;
    if (c->request==UINT64_MAX) return -EOVERFLOW;
    ++c->request;
    int32_t state[DG_S_WORDS]={}, d[DG_S_SHARDS][DG_S_ROWS]={}, result[DG_S_WORDS]={};
    std::memcpy(state,p,DG_S_N*sizeof(int32_t)); state[256]=1;
    if (!exchange(c,begin,0,nullptr,d)) return -EPROTO;
    unsigned steps=0;
    for (int k=1;k<=hi;++k) {
        if (!exchange(c,round,unsigned(k),state,d)) return -EPROTO;
        int delta=0;
        for (int i=0;i<DG_S_N;++i) {
            int32_t v=state[i]+d[i/DG_S_ROWS][i%DG_S_ROWS]/256;
            if (v>32767) v=32767;
            if (v<-32768) v=-32768;
            int diff=v-state[i]; if (diff<0) diff=-diff;
            if (diff>delta) delta=diff;
            state[i]=v;
        }
        steps=unsigned(k); result[256]=k; result[257]=delta;
        if (k>=lo && delta<=tol) { result[258]=1; break; }
    }
    if (!exchange(c,end,steps,nullptr,d)) return -EPROTO;
    std::memcpy(result,state,DG_S_N*sizeof(int32_t));
    std::memcpy(out,result,sizeof(result));
    const uint64_t frames=2ull*DG_S_SHARDS*(steps+2);
    *stats={c->epoch,c->request,steps,frames,4ull*DG_S_SHARDS*(DG_S_WORDS+DG_S_ROWS)*steps,32ull*frames};
    return 0;
}
