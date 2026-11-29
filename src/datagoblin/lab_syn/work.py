"""LAB-SYN-01: exact bridges among stopping, observability, sharing and proof cost.

Finite fixtures supply checkable constraints on new theorem proposals. They
are independently constructed, not evidence of trained-model generalization.
"""
from __future__ import annotations

import itertools as it
import random
from fractions import Fraction as F
from functools import lru_cache

TRACKS = (
    "decision_monitor", "predictive_quotient", "rank_allocation",
    "prefix_liveness", "supervision_alias", "gated_stability",
)
SOURCES = {
    "decision_monitor": ("EVALSA-04B", "EVALSA-04", "BPD", "RMP-MG"),
    "predictive_quotient": ("LSA-02", "EVALSA-04", "RMP-MG", "PROGRAMS"),
    "rank_allocation": ("LSA-02", "BPD", "CPU-LOOP-02", "RMP-MG"),
    "prefix_liveness": ("CERTSTOP", "PCB", "RH-COMP", "EVALSA-04"),
    "supervision_alias": ("LSA-02", "HORN-GATE", "RMP-MG", "EVALSA-04B"),
    "gated_stability": ("HG-EPD", "LSA-02", "BPD", "EVALSA-04"),
}
QUESTIONS = {
    "decision_monitor": (
        "Generalize decision-dark fibers from binary STOP/CONTINUE to a finite depth/action menu. "
        "Develop a necessary and sufficient decision-sufficiency condition, prove an acquisition "
        "bound with complementary monitors, and separate committed-depth utility from fully adaptive "
        "future stopping. Specify what native BPD measurements would identify the required values."
    ),
    "predictive_quotient": (
        "Develop a costed causal-observation quotient for a typed dispatch monoid. Give a precise "
        "relationship between row-space closure, finite horizon action-dependent observability, "
        "and preservation of decision-specific functionals. Determine when a smaller interface "
        "is justified and when a scalar value collision fails to preserve counterfactual decisions."
    ),
    "rank_allocation": (
        "Develop a recurrence-aware parameter-compression objective for shared physical operators. "
        "Relate the telescoping error of ordered compositions to directional sensitivities, "
        "parameter sharing and schedule ordering. Find a counterexample to locally optimal "
        "rank allocation, or state sufficient conditions for separability. Derive a sound "
        "BPD-guided experiment that distinguishes approximation error from schedule change."
    ),
    "prefix_liveness": (
        "Unify proof DAG liveness and fixed-history causal prefix reuse under a memory cap. "
        "Specify a state sufficient for an exact online or offline cache policy, a lower bound "
        "and its assumptions, and a condition for reuse to preserve semantics. Distinguish "
        "forward block visits, allocated memory, live KV memory and measured kernel time."
    ),
    "supervision_alias": (
        "Study supervision-site selection as identification of an execution operator rather "
        "than merely fitting a final answer. Analyze mixed-depth aliases, depth-one anchors, "
        "coprime schedules and partial readouts. Derive a structural obstruction to extrapolation "
        "and a falsifiable intermediate-supervision recipe with shuffled-label controls."
    ),
    "gated_stability": (
        "Develop a local-to-global error certificate for state-dependent gated recurrent updates. "
        "Derive the gate-derivative contribution and show why convex interpolation alone does "
        "not ensure contraction. Connect a valid uniform bound to decision margins and residual "
        "stopping certificates. Specify a signed-radius intervention, sham and prospective test."
    ),
}
RULES = {
    "decision_monitor": (
        "The hidden atom has integer prior weight. Utility of committing to depth d is reward[d] "
        "minus depth_price*d (all integer units). Full-information reference chooses the largest "
        "utility. Three one-use probes return bits with P(1|atom)=numerator/4; independent conditional "
        "on atom, nonnegative prices. Buy probes adaptively then choose one fixed depth, maximizing "
        "expected utility minus costs. Greedy purchases the best single probe only if the immediate "
        "expected net improvement is strictly positive; ties choose the lowest probe index. "
        "Report oracle_utility, blind_utility, optimal_net, greedy_net, all_net as exact rationals."
    ),
    "predictive_quotient": (
        "State is an n-bit vector. A row mask r measures parity(r & x); each transition's n row masks "
        "give its output bits. The observation of a selected sensor set contains those parity "
        "readings after every binary dispatch word of lengths 0..horizon. Target observations "
        "are the target rows after the same words. Select a subset preserving every target reading "
        "(equal selected observations imply equal target observations). Report full_rank of the "
        "all-sensor pullback span, target_rank, min_cost of an admissible sensor subset, "
        "min_sensors among min-cost subsets, and target_classes."
    ),
    "rank_allocation": (
        "Each physical module has a full 2x2 integer matrix, and a rank-at-most-one variant obtained "
        "by zeroing its second row. Choose one variant per module, shared across all visits. "
        "Memory cost is sum of the selected module costs, not per-visit charges. Execute words left "
        "to right on column vectors. On the two basis vectors the squared output error sums to "
        "the squared Frobenius difference between approximate and full composed maps. "
        "Respect the memory cap; report min_cyclic_error, min_grouped_error, min_worst_error "
        "over both words, cyclic_full_rank_modules (fewest full modules among cyclic optima), "
        "and full_order_gap (squared Frobenius distance between full words)."
    ),
    "prefix_liveness": (
        "Requests are a sequence [history_id,depth]. The number of fixed prompt tokens P for each "
        "history is supplied. A retained depth snapshot (history,d) has memory 1+d. Additive memory "
        "is stipulated; no other implicit shared-prefix storage. To answer (h,d) reuse the largest "
        "retained depth e<=d of that history, costing P*(10*(d-e)+3); if absent, cold cost P*(10*d+4). "
        "Every tail is regenerated. After serving, retain any subset of the old snapshots plus the "
        "newly computed (h,d), of total memory <= cap. No intermediate snapshot is created for free. "
        "Start empty. Report cold_visits, optimal_visits (known request sequence), "
        "one_recent_visits (keep only most recent served snapshot if it fits), and min_required_memory "
        "to achieve optimal_visits with smallest cap from 0 through the supplied cap."
    ),
    "supervision_alias": (
        "Over GF(3), all 81 two-by-two matrices are candidates for the unknown operator T. "
        "For the given target matrix, supervision at depth d exposes the first row of T^d. "
        "Each depth has an explicit cost. Select a subset within the cost cap; compatible matrices "
        "match every supervised row of the target. A compatible matrix may disagree at the "
        "declared extrapolation depth. Report terminal_aliases (compatible using only largest "
        "offered depth, regardless of cost), anchor_aliases (using only depth 1), "
        "min_ood_bad (fewest compatible matrices disagreeing at extrapolation), "
        "min_aliases_at_best (fewest compatible among min_ood_bad subsets), "
        "and min_cost_at_best (least cost after both objectives). Counts include the target."
    ),
    "gated_stability": (
        "On x in [0,1], proposal U(x)=a*x+b and gate g(x)=c*x+d for each listed candidate. "
        "T(x)=x+g(x)*(U(x)-x). Every coefficient is a rational string. For each gate compute "
        "the exact Lipschitz constant L=max(|T'(0)|,|T'(1)|) (T is quadratic). "
        "For each declared update-error epsilon, after k visits with initial error zero, "
        "the bound E_k=epsilon*sum_{j=0}^{k-1} L^j. The strict decision certificate holds "
        "if E_k<margin. Report L_0,L_1,L_2,E_0,E_1,E_2,contractive_count,certified_count. "
        "These are analytic bounds under the stipulated interval-invariance and error hypotheses; "
        "check invariance separately in your derivation."
    ),
}


def monitor_fixture(rng):
    # Multi-depth payoff combines a delayed breakthrough, decoy, and
    # overshoot. Randomized prior/costs preserve a correlated latent nuisance.
    rewards = [[4,5,4,12],[6,10,8,6],[5,5,9,8],[8,7,6,5]]
    for row in rewards:
        for i in range(4):
            row[i] += rng.randrange(-1,2)
    return {"weights":[rng.randint(1,4) for _ in rewards],"rewards":rewards,
            "depth_price":rng.choice((1,2,3)),"probes":[[0,0,4,4],[0,4,0,4],[1,3,3,1]],
            "prices":[rng.choice(("1/4","1/2","3/4")) for _ in range(3)]}


def monitor(p, independent=False):
    prior=tuple(F(w,sum(p["weights"])) for w in p["weights"])
    u=[[F(r-p["depth_price"]*d) for d,r in enumerate(row)] for row in p["rewards"]]
    prices=list(map(F,p["prices"]));cols=p["probes"]
    n=len(cols)
    def terminal(m):
        return max(sum(m[i]*u[i][a] for i in range(len(m))) for a in range(len(u[0])))
    def children(m,j):
        return tuple(tuple(m[i]*F(cols[j][i] if bit else 4-cols[j][i],4) for i in range(len(m)))
                     for bit in (0,1))
    @lru_cache(None)
    def dp(m,remaining,kind):
        stop=terminal(m);mass=sum(m)
        if not remaining or not mass:
            return stop
        opts=[]
        for j in remaining:
            sub=tuple(k for k in remaining if k!=j)
            c=children(m,j)
            immediate=sum(terminal(x) for x in c)-prices[j]*mass
            opts.append((immediate,j,sub,c))
        if kind=="greedy":
            one,j,sub,c=max(opts,key=lambda x:(x[0],-x[1]))
            return stop if one<=stop else sum(dp(x,sub,kind) for x in c)-prices[j]*mass
        if kind=="all":
            _,j,sub,c=opts[0]
            return sum(dp(x,sub,kind) for x in c)-prices[j]*mass
        return max([stop]+[sum(dp(x,sub,kind) for x in c)-prices[j]*mass for _,j,sub,c in opts])
    remaining=tuple(range(n))
    out={"oracle_utility":sum(prior[i]*max(row) for i,row in enumerate(u)),
         "blind_utility":terminal(prior),"optimal_net":dp(prior,remaining,"optimal"),
         "greedy_net":dp(prior,remaining,"greedy"),"all_net":dp(prior,remaining,"all")}
    if independent:
        # Independent observation-history enumeration for each acquisition
        # strategy, with direct Bayesian conditioning on the public prior.
        # It never passes posterior vectors through recursion.
        @lru_cache(None)
        def rec(hist,kind):
            m=list(prior)
            for j,bit in hist:
                for i in range(len(m)):
                    m[i]*=F(cols[j][i] if bit else 4-cols[j][i],4)
            mass=sum(m)
            payoff=[sum(w*row[d] for w,row in zip(m,u,strict=True)) for d in range(len(u[0]))]
            stop=max(payoff)
            remaining2=[j for j in range(n) if j not in {k for k,_ in hist}]
            if kind=="blind" or not remaining2 or not mass:return stop
            if kind=="greedy":
                test=[(sum(rec(hist+((j,b),),"blind") for b in (0,1))-mass*prices[j],j)
                      for j in remaining2]
                val,j=max(test,key=lambda v:(v[0],-v[1]))
                if val<=stop:return stop
                remaining2=[j]
            elif kind=="all":
                remaining2=remaining2[:1]
            choices=[sum(rec(hist+((j,b),),kind) for b in (0,1))-mass*prices[j] for j in remaining2]
            return max([stop]+choices) if kind=="optimal" else choices[0]
        check={"oracle_utility":sum(prior[i]*max(row) for i,row in enumerate(u)),
               **{key:rec((),mode) for key,mode in (("blind_utility","blind"),("optimal_net","optimal"),
                   ("greedy_net","greedy"),("all_net","all"))}}
        if check!=out:raise AssertionError("monitor independent mismatch")
    return out


def parity(x):
    return x.bit_count()%2


def move(rows,x):
    return sum(parity(r&x)<<i for i,r in enumerate(rows))


def words(h):
    return [w for d in range(h+1) for w in it.product((0,1),repeat=d)]


def pullback(row,matrix):
    v=0
    for i,r in enumerate(matrix):
        if row>>i&1:v^=r
    return v


def span(rows):
    basis={}
    for x in rows:
        while x:
            j=x.bit_length()-1
            if j in basis:x^=basis[j]
            else:basis[j]=x;break
    return basis


def in_span(x,basis):
    while x:
        j=x.bit_length()-1
        if j not in basis:return False
        x^=basis[j]
    return True


def quotient_fixture(rng):
    n=4
    matrices=[[rng.randrange(1,1<<n) for _ in range(n)] for _ in range(2)]
    sensors=[1,2,4,8,rng.randrange(1,16)]
    return {"n":n,"transitions":matrices,"sensors":sensors,"target":[rng.randrange(1,16)],
            "costs":[rng.randint(1,6) for _ in sensors],"horizon":rng.choice((1,2))}


def quotient(p,independent=False):
    ws=words(p["horizon"])
    matrices=p["transitions"]
    def rows(rs):
        result=[]
        for w in ws:
            for r in rs:
                v=r
                for a in reversed(w):v=pullback(v,matrices[a])
                result.append(v)
        return result
    target=rows(p["target"])
    tb=span(target)
    def signature(rs,x):
        result=[]
        for w in ws:
            z=x
            for a in w:z=move(matrices[a],z)
            result.extend(parity(r&z) for r in rs)
        return tuple(result)
    def signature_map(rs):
        return [signature(rs,x) for x in range(1<<p["n"])]
    all_rank=len(span(rows(p["sensors"])))
    min_cost=None;min_sensors=None
    for flags in it.product((0,1),repeat=len(p["sensors"])):
        rs=[r for r,f in zip(p["sensors"],flags,strict=True) if f]
        b=span(rows(rs))
        ok=all(in_span(v,b) for v in target)
        if independent:
            groups={}
            for s,t in zip(signature_map(rs),signature_map(p["target"]),strict=True):
                groups.setdefault(s,set()).add(t)
            if ok!=all(len(v)==1 for v in groups.values()):raise AssertionError("quotient mismatch")
        if ok:
            k=(sum(c*f for c,f in zip(p["costs"],flags,strict=True)),sum(flags))
            if min_cost is None or k<(min_cost,min_sensors):min_cost,min_sensors=k
    if min_cost is None:raise AssertionError("basis sensors should suffice")
    result={"full_rank":all_rank,"target_rank":len(tb),"min_cost":min_cost,
            "min_sensors":min_sensors,"target_classes":2**len(tb)}
    if independent:
        assert len(set(signature_map(p["sensors"])))==2**all_rank
        assert len(set(signature_map(p["target"])))==result["target_classes"]
    return result


def mm(a,b,mod=None):
    ans=[[sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    return ans if mod is None else [[x%mod for x in row] for row in ans]


def apply(a,x):
    return [sum(r[j]*x[j] for j in range(2)) for r in a]


def compose(mats,word,mod=None):
    out=[[1,0],[0,1]]
    for j in word:out=mm(mats[j],out,mod)
    return out


def sqdiff(a,b):
    return sum((x-y)**2 for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))


def rank_fixture(rng):
    mats=[[[rng.randint(-2,3) for _ in range(2)] for _ in range(2)] for _ in range(3)]
    # All choices share the same actual physical module, including repeat visits.
    cyclic=list(range(3))*2;grouped=[0,0,1,1,2,2]
    return {"full":mats,"rank1_cost":[2,2,2],"full_cost":[4,4,4],
            "cap":rng.choice((8,10)),"cyclic":cyclic,"grouped":grouped}


def rank_allocation(p,independent=False):
    full=p["full"];ws=[p["cyclic"],p["grouped"]]
    target=[compose(full,w) for w in ws]
    scores=[]
    for flags in it.product((0,1),repeat=len(full)):
        if sum(p["full_cost"][i] if f else p["rank1_cost"][i] for i,f in enumerate(flags))>p["cap"]:
            continue
        mats=[a if f else [a[0],[0,0]] for a,f in zip(full,flags,strict=True)]
        errors=[sqdiff(compose(mats,w),t) for w,t in zip(ws,target,strict=True)]
        if independent:
            via=[]
            for w in ws:
                e=0
                for x in ([1,0],[0,1]):
                    a=list(x);b=list(x)
                    for i in w:a=apply(mats[i],a);b=apply(full[i],b)
                    e+=sum((j-k)**2 for j,k in zip(a,b,strict=True))
                via.append(e)
            if via!=errors:raise AssertionError("composition mismatch")
        scores.append((errors[0],errors[1],sum(flags)))
    return {"min_cyclic_error":min(x[0] for x in scores),"min_grouped_error":min(x[1] for x in scores),
            "min_worst_error":min(max(x[:2]) for x in scores),
            "cyclic_full_rank_modules":min(x[2] for x in scores if x[0]==min(v[0] for v in scores)),
            "full_order_gap":sqdiff(*target)}


def cache_fixture(rng):
    return {"tokens":{"a":rng.randint(2,6),"b":rng.randint(2,6)},
            "requests":[["a",1],["b",2],["a",3],["b",1],["a",2],["b",3]],
            "cap":rng.choice((3,4,5,6))}


def cache_cost(p,cache,req):
    h,d=req
    e=max((z for g,z in cache if g==h and z<=d),default=0)
    return p["tokens"][h]*(10*(d-e)+3+(e==0))


def cache_successors(cache,req,cap):
    pool=sorted(set(cache)|{req})
    return [tuple(pool[i] for i,b in enumerate(bits) if b) for bits in it.product((0,1),repeat=len(pool))
            if sum((1+pool[i][1])*b for i,b in enumerate(bits))<=cap]


def cache_optimum(p,cap,independent):
    seq=[tuple(x) for x in p["requests"]]
    if independent:
        # Enumerate complete retention paths from scratch. No merged-state
        # DP or use of the primary cost/transition helpers.
        best=None
        def walk(j,held,total):
            nonlocal best
            if j==len(seq):
                best=total if best is None else min(best,total);return
            h,d=seq[j]
            old=[k for g,k in held if g==h and k<=d]
            x=p["tokens"][h]*(10*d+4 if not old else 10*(d-max(old))+3)
            pool=set(held)|{seq[j]}
            for k in range(len(pool)+1):
                for keep in it.combinations(sorted(pool),k):
                    if sum(1+z for _,z in keep)<=cap:walk(j+1,keep,total+x)
        walk(0,(),0)
        return best
    @lru_cache(None)
    def dp(j,cache):
        if j==len(seq):return 0
        req=seq[j]
        return cache_cost(p,cache,req)+min(dp(j+1,x) for x in cache_successors(cache,req,cap))
    return dp(0,())


def prefix_liveness(p,independent=False):
    cold=sum(p["tokens"][h]*(10*d+4) for h,d in p["requests"])
    recent=0;cache=()
    for h,d in p["requests"]:
        recent+=cache_cost(p,cache,(h,d))
        cache=((h,d),) if d+1<=p["cap"] else ()
    opts=[cache_optimum(p,cap,False) for cap in range(p["cap"]+1)]
    if independent and opts!=[cache_optimum(p,cap,True) for cap in range(p["cap"]+1)]:
        raise AssertionError("cache enumeration mismatch")
    return {"cold_visits":cold,"optimal_visits":opts[-1],"one_recent_visits":recent,
            "min_required_memory":opts.index(opts[-1])}


def alias_fixture(rng):
    matrix=[[rng.randrange(3) for _ in range(2)] for _ in range(2)]
    return {"target":matrix,"depths":[1,2,3,4,6],"costs":[2,1,2,1,1],
            "cap":rng.choice((2,3,4)),"extrapolation":rng.choice((5,7,8))}


def alias(p,independent=False):
    all_mats=[[list(t[:2]),list(t[2:])] for t in it.product(range(3),repeat=4)]
    def read(m,d):
        return tuple(compose([m],[0]*d,3)[0])
    def independent_read(m,d):
        ans=[]
        for x in ([1,0],[0,1]):
            y=list(x)
            for _ in range(d):y=[v%3 for v in apply(m,y)]
            ans.append(y[0])
        return tuple(ans)
    ds=p["depths"]+[p["extrapolation"]]
    table=[[read(m,d) for d in ds] for m in all_mats]
    if independent and table!=[[independent_read(m,d) for d in ds] for m in all_mats]:
        raise AssertionError("alias mismatch")
    target=[read(p["target"],d) for d in ds]
    scores=[]
    for flags in it.product((0,1),repeat=len(p["depths"])):
        cost=sum(f*c for f,c in zip(flags,p["costs"],strict=True))
        if cost>p["cap"]:continue
        compatible=[r for r in table if all(not f or r[i]==target[i] for i,f in enumerate(flags))]
        scores.append((sum(r[-1]!=target[-1] for r in compatible),len(compatible),cost))
    bad,n,cost=min(scores)
    k=p["depths"].index(max(p["depths"]))
    return {"terminal_aliases":sum(r[k]==target[k] for r in table),
            "anchor_aliases":sum(r[0]==target[0] for r in table),"min_ood_bad":bad,
            "min_aliases_at_best":n,"min_cost_at_best":cost}


def gate_fixture(rng):
    # U maps [0,1] into itself; each gate is affine in [0,1].
    a=rng.choice(("1/2","1/3","-1/2"))
    b="1/2" if a.startswith("-") else "1/4"
    return {"U":[a,b],"gates":[["0","1/2"],["1","0"],["-1","1"]],
            "epsilon":rng.choice(("1/100","1/50","1/25")),
            "k":rng.choice((3,4,6)),"margin":rng.choice(("1/10","1/8","1/5"))}


def gated(p,independent=False):
    a,b=map(F,p["U"]);eps=F(p["epsilon"]);margin=F(p["margin"]);k=p["k"]
    result={};ls=[];errors=[]
    for i,(cc,dd) in enumerate(p["gates"]):
        c,d=F(cc),F(dd)
        qa=c*(a-1);qb=1+c*b+d*(a-1)
        L=max(abs(qb),abs(2*qa+qb))
        E=eps*sum(L**j for j in range(k))
        if independent:
            # For a quadratic, the secant slopes over half-intervals
            # identify its affine derivative at both endpoints.
            def T(x):return x+(c*x+d)*((a-1)*x+b)
            s0=2*(T(F(1,2))-T(F(0)));s1=2*(T(F(1))-T(F(1,2)))
            other=max(abs((3*s0-s1)/2),abs((3*s1-s0)/2))
            e=F(0)
            for _ in range(k):e=L*e+eps
            if other!=L or e!=E:raise AssertionError("gate derivative mismatch")
            assert all(0<=T(F(j,64))<=1 for j in range(65))
        result[f"L_{i}"]=L;result[f"E_{i}"]=E;ls.append(L);errors.append(E)
    result["contractive_count"]=sum(l<1 for l in ls)
    result["certified_count"]=sum(e<margin for e in errors)
    return result


BUILDERS=dict(zip(TRACKS,(monitor_fixture,quotient_fixture,rank_fixture,cache_fixture,alias_fixture,gate_fixture),strict=True))
SOLVERS=dict(zip(TRACKS,(monitor,quotient,rank_allocation,prefix_liveness,alias,gated),strict=True))


def build(track,seed):
    if track not in BUILDERS or type(seed) is not int:raise ValueError("registered track and seed required")
    return BUILDERS[track](random.Random(seed))


def solve(track,p):
    if track not in SOLVERS:raise ValueError("unknown track")
    result=SOLVERS[track](p,True)
    return {k:str(v) for k,v in result.items()}
