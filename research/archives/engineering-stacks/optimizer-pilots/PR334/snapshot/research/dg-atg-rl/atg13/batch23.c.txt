/* Fixed-rule batch kernel. Precompute exact homogeneous mass coefficients offline.
 * Buffers must be valid. On failure caller discards the entire output batch. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#define LIM 16
#define MUL(a,b,out) do { if (__builtin_mul_overflow((a),(b),&(out))) return -2; } while (0)
#define ADD(a,b,out) do { if (__builtin_add_overflow((a),(b),&(out))) return -2; } while (0)

int atg_counts(int n,int degree,int64_t state,int sb,int pb,const int64_t *coeff,
               const int *exp,const int64_t *num,const int *ob,int64_t *out);

int batch_old(int n,int d,int sb,int pb,const int64_t *coef,const int *exp,
              const int64_t *num,const int *ob,const int64_t *states,size_t count,int64_t *out) {
    for (size_t j=0;j<count;j++) {
        int rc=atg_counts(n,d,states[j],sb,pb,coef,exp,num,ob,out+j*n);
        if (rc) return rc;
    }
    return 0;
}

int batch_fixed(int n,int d,int sb,int pb,const int64_t *coef,
                const int64_t *states,size_t count,int64_t *out) {
    if (!coef || !states || !out || n<1 || n>LIM || d<0 || d>8 || sb<1 || sb>30 || pb<1 || pb>30) return -1;
    int64_t scale=INT64_C(1)<<sb, budget=INT64_C(1)<<pb;
    for (size_t j=0;j<count;j++) {
        int64_t s=states[j], mass[LIM], q[LIM], rem[LIM], total=0, assigned=0;
        if (s<0 || s>scale) return -1;
        for (int i=0;i<n;i++) {
            const int64_t *row=coef+i*(d+1);
            int64_t v=row[d];
            for (int k=d-1;k>=0;k--) { MUL(v,s,v); ADD(v,row[k],v); }
            if (v<=0) return -1;
            mass[i]=v; ADD(total,v,total);
        }
        for (int i=0;i<n;i++) {
            int64_t v;
            MUL(mass[i],budget,v);
            q[i]=v/total; rem[i]=v%total; ADD(assigned,q[i],assigned);
        }
        if (assigned>budget || budget-assigned>=n) return -1;
        for (int64_t k=assigned;k<budget;k++) {
            int best=0;
            for (int i=1;i<n;i++) if (rem[i]>rem[best]) best=i;
            if (rem[best]<0) return -1;
            q[best]++; rem[best]=-1;
        }
        for (int i=0;i<n;i++) out[j*n+i]=q[i];
    }
    return 0;
}

/* Matched precomputed-coefficient FP64 comparator, not a certified runtime. */
int batch_double(int n,int d,int sb,int pb,const double *coef,
                 const int64_t *states,size_t count,int64_t *out) {
    if (!coef || !states || !out || n<1 || n>LIM || d<0 || d>8 || sb<1 || sb>30 || pb<1 || pb>30) return -1;
    int64_t scale=INT64_C(1)<<sb, budget=INT64_C(1)<<pb;
    for (size_t j=0;j<count;j++) {
        int64_t s=states[j],q[LIM],assigned=0;
        double mass[LIM],rem[LIM],total=0.;
        if (s<0 || s>scale) return -1;
        for (int i=0;i<n;i++) {
            const double *row=coef+i*(d+1);
            double v=row[d];
            for (int k=d-1;k>=0;k--) v=v*(double)s+row[k];
            if (!isfinite(v) || v<=0.) return -1;
            mass[i]=v; total+=v;
        }
        if (!isfinite(total)) return -1;
        for (int i=0;i<n;i++) {
            double v=mass[i]*(double)budget/total;
            q[i]=(int64_t)v; rem[i]=v-(double)q[i]; assigned+=q[i];
        }
        if (assigned>budget || budget-assigned>=n) return -1;
        for (int64_t k=assigned;k<budget;k++) {
            int best=0;
            for (int i=1;i<n;i++) if (rem[i]>rem[best]) best=i;
            if (rem[best]<0.) return -1;
            q[best]++; rem[best]=-1.;
        }
        for (int i=0;i<n;i++) out[j*n+i]=q[i];
    }
    return 0;
}
