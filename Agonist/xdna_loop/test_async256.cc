#include "async256.h"
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <chrono>
#include <initializer_list>

using A=std::unique_ptr<dg_async,decltype(&dg_async_free)>;
using D=std::unique_ptr<dg_dyn,decltype(&dg_dyn_free)>;
static uint32_t rng=0xabee3ff1u;
static uint32_t next() { rng=rng*1664525u+1013904223u; return rng; }
static void poison_case(const int8_t *w,const dg_async_fault &f,int expected,bool early=false) {
    A a(dg_async_create(),dg_async_free); assert(a && !dg_async_load(a.get(),w));
    int32_t p[DG_S_WORDS]={},out[DG_S_WORDS]; p[256]=early?1:4; p[257]=4;
    for(auto &v:out) v=12345;
    dg_dyn_stats stats{99,99,99,99,99,99};
    unsigned ms=expected==-ETIMEDOUT?100:5000;
    auto start=std::chrono::steady_clock::now();
    assert(dg_async_run(a.get(),p,out,&stats,ms,&f)==expected);
    auto elapsed=std::chrono::steady_clock::now()-start;
    if(expected==-ETIMEDOUT) assert(elapsed>=std::chrono::milliseconds(ms));
    for(auto v:out) assert(v==12345);
    assert(stats.epoch==99 && stats.request==99 && stats.rounds==99 && stats.frames==99 &&
           stats.payload_bytes==99 && stats.header_bytes==99);
    assert(dg_async_run(a.get(),p,out,&stats,5000,nullptr)==-EPROTO);
    assert(dg_async_load(a.get(),w)==-EPROTO);
}
int main() {
    static int8_t w[DG_S_WEIGHT];
    A a(dg_async_create(),dg_async_free); D d(dg_dyn_create(),dg_dyn_free); assert(a && d);
    int32_t p[DG_S_WORDS]={},out[DG_S_WORDS],expected[DG_S_WORDS];
    dg_dyn_stats sa{},sd{};
    assert(dg_async_run(a.get(),p,out,&sa,1000,nullptr)==-ENODEV);
    unsigned good=0,bad=0,rounds=0;
    for(int seed=0;seed<32;++seed) {
        for(int i=0;i<DG_S_WEIGHT;++i) {
            switch(seed%8) {
                case 0: w[i]=0; break;
                case 1: w[i]=i/DG_S_N==i%DG_S_N?-128:0; break;
                case 2: w[i]=-128; break;
                case 3: w[i]=127; break;
                case 4: w[i]=static_cast<int8_t>(int(next()%7u)-3); break;
                default: w[i]=static_cast<int8_t>(int((next()>>16)%256u)-128);
            }
        }
        assert(!dg_async_load(a.get(),w) && !dg_dyn_load(d.get(),w));
        std::memset(w,0,sizeof(w));
        for(int batch=0;batch<4;++batch) for(int j=0;j<DG_S_JOBS;++j) {
            std::memset(p,0,sizeof(p));
            for(int i=0;i<DG_S_N;++i) {
                p[i]=int((next()>>8)%65536u)-32768;
                if(seed%8==2) p[i]=-32768;
                if(seed%8==3) p[i]=32767;
            }
            const int k=1+(batch*DG_S_JOBS+j)%DG_S_ROUNDS;
            p[256]=j%2?k:1; p[257]=k; p[258]=j%2?0:8;
            if(j==3 && batch==2) p[257]=9;
            if(j==3 && batch==3) p[0]=32768;
            for(auto &v:out) v=12345;
            sa={99,99,99,99,99,99};
            int ref=dg_dyn_run(d.get(),p,expected,&sd);
            int rc=dg_async_run(a.get(),p,out,&sa,5000,nullptr);
            assert(rc==ref);
            if(rc) { assert(rc==-EINVAL && sa.epoch==99); for(auto v:out) assert(v==12345); ++bad; continue; }
            assert(!std::memcmp(out,expected,sizeof(out)));
            assert(sa.epoch==sd.epoch && sa.request==sd.request && sa.rounds==sd.rounds && sa.frames==sd.frames);
            assert(sa.payload_bytes==sd.payload_bytes && sa.header_bytes==36*sa.frames);
            ++good; rounds+=unsigned(sa.rounds);
        }
    }
    a.reset(); d.reset();
    unsigned faults=0;
    // All four shards and all three phases, including END before commit.
    for(unsigned s=0;s<4;++s) for(unsigned phase=1;phase<=3;++phase) {
        unsigned step=phase==1?0:phase==2?2:4;
        for(unsigned kind:{unsigned(DG_A_DROP_COMMAND),unsigned(DG_A_DROP_REPLY),unsigned(DG_A_STALL),
                           unsigned(DG_A_STALE_REPLY),unsigned(DG_A_CORRUPT_REPLY),unsigned(DG_A_BAD_COMMAND),
                           unsigned(DG_A_CORRUPT_COMMAND)}) {
            poison_case(w,{kind,s,phase,step},kind<=DG_A_STALL?-ETIMEDOUT:-EPROTO); ++faults;
        }
        if(phase!=1) { poison_case(w,{DG_A_DUPLICATE_REPLY,s,phase,step},-EPROTO); ++faults; }
        if(phase==2) { poison_case(w,{DG_A_BAD_DOT,s,phase,step},-EPROTO); ++faults; }
    }
    poison_case(w,{DG_A_STALE_REPLY,0,2,2},-ENOMSG,true); ++faults;
    // Invalid fault specification and timeout are caller errors, not poisoning.
    A fresh(dg_async_create(),dg_async_free); assert(fresh && !dg_async_load(fresh.get(),w));
    std::memset(p,0,sizeof(p)); p[256]=p[257]=1;
    dg_async_fault invalid{DG_A_BAD_DOT,0,1,0};
    assert(dg_async_run(fresh.get(),p,out,&sa,0,nullptr)==-EINVAL);
    assert(dg_async_run(fresh.get(),p,out,&sa,1000,&invalid)==-EINVAL);
    assert(!dg_async_run(fresh.get(),p,out,&sa,5000,nullptr) && sa.request==1);
    std::printf("PASS: 32 epochs, %u valid, %u invalid, %u rounds, %u fault cases\n",good,bad,rounds,faults);
}
