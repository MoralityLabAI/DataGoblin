#include "session256.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
extern "C" {
#include "xdna_loop.h"
}
static uint32_t rng=0xabee3ff1u;
static uint32_t next() { rng=rng*1664525u+1013904223u; return rng; }
int main() {
    static int8_t w[DG_S_WEIGHT], packed[DG_S_WEIGHT];
    int32_t input[DG_S_BATCH], output[DG_S_BATCH];
    unsigned cases=0, valid=0, invalid=0, checks=0, slots=0, active=0;
    for (int seed=0;seed<32;++seed) {
        for (int i=0;i<DG_S_WEIGHT;++i) {
            switch(seed%8) {
                case 0: w[i]=0; break;
                case 1: w[i]=i/DG_S_N==i%DG_S_N?-128:0; break;
                case 2: w[i]=-128; break;
                case 3: w[i]=127; break;
                case 4: w[i]=static_cast<int8_t>(int(next()%7u)-3); break;
                default: w[i]=static_cast<int8_t>(int((next()>>16)%256u)-128);
            }
        }
        dg_pack256(w,packed);
        for(int r=0;r<DG_S_N;++r) for(int j=0;j<DG_S_N;++j)
            assert(packed[(r/8)*8*DG_S_N+j*8+r%8]==w[r*DG_S_N+j]);
        struct dg_q8 q={w,DG_S_N};
        for(int batch=0;batch<4;++batch) {
            for(int i=0;i<DG_S_BATCH;++i) input[i]=0;
            for(int job=0;job<DG_S_JOBS;++job) {
                int32_t *p=input+job*DG_S_WORDS;
                for(int i=0;i<DG_S_N;++i) {
                    p[i]=int((next()>>8)%65536u)-32768;
                    if(seed%8==2) p[i]=-32768;
                    if(seed%8==3) p[i]=32767;
                }
                int k=1+(batch*DG_S_JOBS+job)%DG_S_ROUNDS;
                p[256]=job%2?k:1; p[257]=k; p[258]=job%2?0:8;
                if(job==3 && batch==2) p[257]=9;
                if(job==3 && batch==3) p[0]=32768;
            }
            dg_session256_cpu(packed,input,output);
            slots+=DG_S_JOBS*DG_S_ROUNDS;
            for(int job=0;job<DG_S_JOBS;++job) {
                const int32_t *p=input+job*DG_S_WORDS,*out=output+job*DG_S_WORDS;
                ++cases;
                if(job==3 && batch>=2) {
                    assert(out[259]==-1);
                    for(int i=0;i<DG_S_WORDS;++i) if(i!=259) assert(out[i]==0);
                    ++invalid; continue;
                }
                int16_t x[DG_S_N],tmp[DG_S_N];
                for(int i=0;i<DG_S_N;++i) x[i]=static_cast<int16_t>(p[i]);
                struct dg_loop_stats s;
                assert(dg_loop_run(x,tmp,DG_S_N,p[256],p[257],p[258],dg_q8_step,&q,&s)==0);
                for(int i=0;i<DG_S_N;++i) assert(out[i]==x[i]);
                assert(out[256]==int(s.steps) && out[257]==int(s.max_delta));
                assert(out[258]==s.converged && out[259]==0);
                for(int i=260;i<DG_S_WORDS;++i) assert(out[i]==0);
                ++valid; checks+=DG_S_N; active+=s.steps;
            }
        }
    }
    std::printf("PASS: %u sessions, %u jobs (%u valid, %u invalid), %u coordinates, %u active/%u scheduled rounds\n",
                cases/DG_S_JOBS,cases,valid,invalid,checks,active,slots);
}
