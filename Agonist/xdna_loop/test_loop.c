#include "xdna_loop.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>

static int fail_second(void *ctx, const int16_t *in, int16_t *out, size_t n) {
    unsigned *calls = ctx;
    if (++*calls == 2) { out[0] = 999; return -EIO; }
    for (size_t i = 0; i < n; ++i) out[i] = in[i] - 1;
    return 0;
}
int main(void) {
    const int8_t w[] = {-128, 0, 0, -128};
    struct dg_q8 q = {w, 2};
    struct dg_loop_stats s;
    int16_t x[] = {128, -128}, tmp[2];
    assert(dg_loop_run(x,tmp,2,3,3,0,dg_q8_step,&q,&s)==0);
    assert(x[0]==16 && x[1]==-16 && s.steps==3 && s.max_delta==16 && !s.converged);
    x[0]=128; x[1]=-128;
    assert(dg_loop_run(x,tmp,2,2,8,8,dg_q8_step,&q,&s)==0);
    assert(x[0]==8 && x[1]==-8 && s.steps==4 && s.max_delta==8 && s.converged);
    const int8_t mixed[] = {0, 64, -64, 0};
    q.weights=mixed; x[0]=256; x[1]=128;
    assert(dg_q8_step(&q,x,tmp,2)==0 && tmp[0]==288 && tmp[1]==64);
    const int8_t grow[] = {127, 0, 0, 127};
    q.weights=grow; x[0]=INT16_MAX; x[1]=INT16_MIN;
    assert(dg_q8_step(&q,x,tmp,2)==0 && tmp[0]==INT16_MAX && tmp[1]==INT16_MIN);
    q.weights=w; x[0]=1; x[1]=-1;
    assert(dg_loop_run(x,tmp,2,3,8,0,dg_q8_step,&q,&s)==0 && s.steps==3 && s.converged);
    assert(dg_loop_run(x,tmp,2,0,8,0,dg_q8_step,&q,&s)==-EINVAL);
    assert(dg_loop_run(x,x,2,1,8,0,dg_q8_step,&q,&s)==-EINVAL);
    assert(dg_loop_run(x,tmp,2,1,65,0,dg_q8_step,&q,&s)==-EINVAL);
    assert(dg_q8_step(&q,x,tmp,1)==-EINVAL);
    unsigned calls=0; x[0]=10; x[1]=20;
    assert(dg_loop_run(x,tmp,2,2,8,0,fail_second,&calls,&s)==-EIO);
    assert(x[0]==9 && x[1]==19 && s.steps==1 && !s.converged);
    puts("PASS: fixed depth, adaptive exit, mixed weights, saturation, minimum depth, invalid inputs, backend failure");
    return 0;
}
