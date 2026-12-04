#include "dynamic256.h"
#include "dynamic256_protocol.hh"
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>

static uint32_t rng=0xabee3ff1u;
static uint32_t next() { rng=rng*1664525u+1013904223u; return rng; }
static void protocol_tests(const int8_t *w) {
    using namespace dg_dynamic;
    Worker a; Tag reply{}; int32_t state[DG_S_WORDS]={}, d[DG_S_ROWS]={}; state[256]=1;
    assert(!a.accept({1,1,0,0,begin},nullptr,nullptr,reply));
    assert(a.load(1,0,w));
    assert(!a.load(3,0,w));
    assert(!a.accept({1,2,0,0,begin},nullptr,nullptr,reply));
    assert(!a.accept({1,1,1,0,round},state,d,reply));
    assert(!a.accept({1,1,0,1,begin},nullptr,nullptr,reply));
    assert(a.accept({1,1,0,0,begin},nullptr,nullptr,reply));
    assert(equal(reply,{1,1,0,0,ack}));
    assert(!a.load(2,0,w));
    assert(!a.accept({1,1,0,0,begin},nullptr,nullptr,reply));
    assert(!a.accept({1,1,0,0,end},nullptr,nullptr,reply));
    assert(!a.accept({1,1,2,0,round},state,d,reply));
    state[0]=32768; assert(!a.accept({1,1,1,0,round},state,d,reply)); state[0]=0;
    assert(!a.accept({2,1,1,0,round},state,d,reply));
    for (unsigned k=1;k<=DG_S_ROUNDS;++k) {
        assert(a.accept({1,1,k,0,round},state,d,reply));
        assert(equal(reply,{1,1,k,0,dots}));
        assert(!a.accept({1,1,k,0,round},state,d,reply));
    }
    assert(!a.accept({1,1,9,0,round},state,d,reply));
    assert(!a.accept({1,1,7,0,end},nullptr,nullptr,reply));
    assert(a.accept({1,1,8,0,end},nullptr,nullptr,reply));
    assert(!a.accept({1,1,8,0,end},nullptr,nullptr,reply));
    assert(!a.accept({1,1,0,0,begin},nullptr,nullptr,reply));
    assert(a.accept({1,2,0,0,begin},nullptr,nullptr,reply));
    assert(a.accept({1,2,1,0,round},state,d,reply));
    assert(a.accept({1,2,1,0,end},nullptr,nullptr,reply));
    assert(a.load(2,0,w));
    assert(!a.accept({1,3,0,0,begin},nullptr,nullptr,reply));
    assert(a.accept({2,1,0,0,begin},nullptr,nullptr,reply));
}
int main() {
    static int8_t w[DG_S_WEIGHT], packed[DG_S_WEIGHT];
    protocol_tests(w);
    std::unique_ptr<dg_dyn,decltype(&dg_dyn_free)> ctx(dg_dyn_create(),dg_dyn_free);
    assert(ctx);
    int32_t in[DG_S_BATCH]={}, fixed[DG_S_BATCH], out[DG_S_WORDS]={};
    dg_dyn_stats stats{};
    assert(dg_dyn_run(ctx.get(),in,out,&stats)==-ENODEV);
    unsigned valid=0, invalid=0, rounds=0;
    uint64_t frames=0,payload=0,headers=0;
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
        assert(dg_dyn_load(ctx.get(),w)==0); dg_pack256(w,packed);
        std::memset(w,0,sizeof(w)); // loaded context must own its weights
        uint64_t req=0;
        for(int batch=0;batch<4;++batch) {
            std::memset(in,0,sizeof(in));
            for(int j=0;j<DG_S_JOBS;++j) {
                int32_t *p=in+j*DG_S_WORDS;
                for(int i=0;i<DG_S_N;++i) {
                    p[i]=int((next()>>8)%65536u)-32768;
                    if(seed%8==2) p[i]=-32768;
                    if(seed%8==3) p[i]=32767;
                }
                const int k=1+(batch*DG_S_JOBS+j)%DG_S_ROUNDS;
                p[256]=j%2?k:1; p[257]=k; p[258]=j%2?0:8;
                if(j==3 && batch==2) p[257]=9;
                if(j==3 && batch==3) p[0]=32768;
            }
            dg_session256_cpu(packed,in,fixed);
            for(int j=0;j<DG_S_JOBS;++j) {
                const int32_t *p=in+j*DG_S_WORDS, *expected=fixed+j*DG_S_WORDS;
                for(auto &v:out) v=12345;
                stats={99,99,99,99,99,99};
                int rc=dg_dyn_run(ctx.get(),p,out,&stats);
                if(expected[259]) {
                    assert(rc==-EINVAL && stats.epoch==99 && stats.request==99);
                    for(auto v:out) assert(v==12345);
                    ++invalid; continue;
                }
                assert(!rc && !std::memcmp(out,expected,sizeof(out)));
                assert(stats.epoch==uint64_t(seed+1) && stats.request==++req);
                assert(stats.rounds==uint64_t(expected[256]));
                assert(stats.frames==8*(stats.rounds+2));
                assert(stats.payload_bytes==5376*stats.rounds && stats.header_bytes==32*stats.frames);
                ++valid; rounds+=unsigned(stats.rounds); frames+=stats.frames;
                payload+=stats.payload_bytes; headers+=stats.header_bytes;
            }
        }
    }
    std::printf("PASS: 32 epochs, %u jobs (%u valid, %u rejected), %u rounds, %llu frames, %llu payload + %llu header bytes\n",
        valid+invalid,valid,invalid,rounds,(unsigned long long)frames,(unsigned long long)payload,(unsigned long long)headers);
}
