/* ATG-22: checked signed-int64 odds kernel (GCC/Clang overflow intrinsics).
 * Arrays: coefficients [n][degree+1], exponents [n][2], output [n].
 * Caller supplies valid buffers. No output writes on error. */
#include <stdint.h>
#include <stddef.h>

#define LIM 16
#define MUL(a,b,out) do { if (__builtin_mul_overflow((a),(b),&(out))) return -2; } while (0)
#define ADD(a,b,out) do { if (__builtin_add_overflow((a),(b),&(out))) return -2; } while (0)

int atg_counts(int n, int degree, int64_t state, int sb, int pb,
               const int64_t *coeff, const int *exp, const int64_t *num,
               const int *ob, int64_t *out) {
    if (!coeff || !exp || !num || !ob || !out || n<1 || n>LIM || degree<0 || degree>8 ||
        sb<1 || sb>30 || pb<1 || pb>30) return -1;
    int64_t scale=INT64_C(1)<<sb, budget=INT64_C(1)<<pb;
    if (state<0 || state>scale) return -1;
    int maxe[2]={0,0};
    int64_t den[2];
    for (int j=0;j<2;j++) {
        if (ob[j]<0 || ob[j]>30 || num[j]<=0) return -1;
        den[j]=INT64_C(1)<<ob[j];
        for (int i=0;i<n;i++) {
            int e=exp[2*i+j];
            if (e<0 || e>8) return -1;
            if (e>maxe[j]) maxe[j]=e;
        }
    }
    int64_t mass[LIM], q[LIM], rem[LIM], total=0, assigned=0;
    for (int i=0;i<n;i++) {
        const int64_t *row=coeff+i*(degree+1);
        int64_t v=row[degree], power=1, term;
        for (int k=degree-1;k>=0;k--) {
            MUL(power,scale,power);
            MUL(v,state,v);
            MUL(row[k],power,term);
            ADD(v,term,v);
        }
        if (v<=0) return -1;
        for (int j=0;j<2;j++) {
            int e=exp[2*i+j];
            for (int k=0;k<maxe[j];k++) { MUL(v,k<e?num[j]:den[j],v); }
        }
        mass[i]=v;
        ADD(total,v,total);
    }
    for (int i=0;i<n;i++) {
        int64_t v;
        MUL(mass[i],budget,v);
        q[i]=v/total; rem[i]=v%total;
        ADD(assigned,q[i],assigned);
    }
    if (assigned>budget || budget-assigned>=n) return -1;
    for (int64_t k=assigned;k<budget;k++) {
        int best=0;
        for (int i=1;i<n;i++) if (rem[i]>rem[best]) best=i;
        if (rem[best]<0) return -1;
        q[best]++; rem[best]=-1;
    }
    for (int i=0;i<n;i++) out[i]=q[i];
    return 0;
}
