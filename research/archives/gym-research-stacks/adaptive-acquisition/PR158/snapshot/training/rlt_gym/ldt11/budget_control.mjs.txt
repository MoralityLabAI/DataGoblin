/* LDT-COMP-11: executed finite exact budget-control curriculum. */
export function ldt11(){
  const assert=(b,m)=>{if(!b)throw Error(m||"assertion")},sum=a=>a.reduce((x,y)=>x+y,0);
  function pop(x){let n=0;while(x){n+=x&1;x>>=1}return n}
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  function world(root,split,balanced){
    const R=rng(20261129+7919*root),hold=split==="heldout";
    const fam=hold?["parity","conjunction","gated_parity","majority"]:["parity","conjunction","majority"];
    const family=fam[root%fam.length],k=hold?6+R(2):3+R(3),N=1<<k,cost=Array.from({length:k},()=>1+R(4));
    let A=3+R(30),B=2+R(16);const gate=1+R(2);
    const positive=Array.from({length:N},(_,x)=>family==="parity"?pop(x)%2===1:family==="conjunction"?x===N-1:family==="majority"?pop(x)>k/2:((x&((1<<gate)-1))===((1<<gate)-1)&&pop(x>>gate)%2===1));
    const P=positive.filter(Boolean).length;
    if(balanced){const ratios=[.35,.7,1,1.4,2.1,3];const budget=sum(cost)*ratios[Math.floor(root/fam.length)%ratios.length];A=Math.max(1,Math.round(budget*N/P));B=Math.max(1,Math.round(budget*N/(N-P)*[.6,1,1.4][R(3)]))}
    return {root,split,family,k,cost,gains:positive.map(x=>x?A:-B)}
  }
  function engine(w){
    const {k,cost,gains}=w,N=1<<k,all=N-1,statsCache=new Map(),cache=new Map(),lookCache=new Map();
    const key=(m,b)=>m*N+b;
    function stats(m,b){let id=key(m,b);if(statsCache.has(id))return statsCache.get(id);
      let mass=0,gain=0,pos=0,npos=0;const u=all^m;for(let x=u;;x=(x-1)&u){const v=gains[x|b];mass++;gain+=v;pos+=Math.max(v,0);npos+=Number(v>0);if(!x)break}
      const s={mass,gain,pos,npos,stop:Math.max(0,gain)};statsCache.set(id,s);return s}
    function options(m,b){const s=stats(m,b),p=[];for(let i=0;i<k;i++)if(!(m>>i&1)){const mask=m|1<<i,one=b|1<<i,l=stats(mask,b),r=stats(mask,one);p.push({i,mask,one,c:cost[i],net:l.stop+r.stop-s.stop-cost[i]*s.mass,spread:Math.abs(l.gain/l.mass-r.gain/r.mass)})}return p}
    const stop=s=>s.gain>0?"C":"D";
    function oracle(m=0,b=0){const id=key(m,b);if(cache.has(id))return cache.get(id);const s=stats(m,b);let best={v:s.stop,a:stop(s)};for(const p of options(m,b)){const v=oracle(p.mask,b).v+oracle(p.mask,p.one).v-p.c*s.mass;if(v>best.v)best={v,a:p.i}}cache.set(id,best);return best}
    function rank(p){return [...p].sort((a,b)=>b.net-a.net||b.spread/b.c-a.spread/a.c||a.c-b.c||a.i-b.i)[0]}
    function features(m,b){const s=stats(m,b),p=options(m,b),total=sum(p.map(q=>q.c)),gross=(s.pos-s.stop)/s.mass,immediate=Math.max(0,...p.map(q=>q.net/s.mass));return {s,p,total,x:[1,Math.log1p(gross),Math.log1p(total),(k-pop(m))/7,Math.log1p(immediate),s.npos/s.mass,Math.log1p(gross/(total||1)),Math.log1p(gross/(p.length?Math.min(...p.map(q=>q.c)):1))]}}
    // Macro full revelation is a feasible plan, hence a lower bound on achievable value.
    // A depth-l lookahead uses it at every leaf. Receding horizon preserves the lower bound.
    function look(m,b,h,macro){const id=[m,b,h,macro].join();if(lookCache.has(id))return lookCache.get(id);
      const {s,p,total}=features(m,b);let best={v:s.stop,a:stop(s)};
      if(macro&&p.length&&s.pos-total*s.mass>best.v)best={v:s.pos-total*s.mass,a:rank(p).i};
      if(h)for(const q of p){const v=look(q.mask,b,h-1,macro).v+look(q.mask,q.one,h-1,macro).v-q.c*s.mass;if(v>best.v)best={v,a:q.i}}
      lookCache.set(id,best);return best}
    function evaluate(arm,score,threshold){const visited=new Map();function go(m,b){const id=key(m,b);if(visited.has(id))return visited.get(id);const {s,p,x,total}=features(m,b),q=rank(p);let a=stop(s);
      if(q){if(arm==="all")a=p[0].i;else if(arm==="greedy")a=q.net>0?q.i:a;else if(arm==="learned")a=score(x)>=threshold?q.i:a;else if(arm==="bundle")a=look(m,b,0,true).a;else if(arm==="two_step")a=look(m,b,2,false).a;else if(arm==="macro_lookahead")a=look(m,b,2,true).a}
      let out={v:a==="C"?s.gain:0,queries:0,cost:0};
      if(typeof a==="number"){const z=p.find(t=>t.i===a),l=go(z.mask,b),r=go(z.mask,z.one);out={v:l.v+r.v-z.c*s.mass,queries:l.queries+r.queries+s.mass,cost:l.cost+r.cost+z.c*s.mass}}
      visited.set(id,out);return out}
      const r=go(0,0);assert(r.v<=oracle().v);
      if(arm==="bundle")assert(r.v>=look(0,0,0,true).v);
      if(arm==="macro_lookahead"){assert(r.v>=look(0,0,2,true).v);assert(r.v>=stats(0,0).stop)}
      return {value:r.v/N,queries:r.queries/N,cost:r.cost/N,regret:(oracle().v-r.v)/N,states:visited.size}}
    function samples(){oracle();return [...cache].flatMap(([id,o])=>{const m=Math.floor(id/N),b=id%N;return m===all?[]:[{x:features(m,b).x,y:Number(typeof o.a==="number")} ]})}
    function trace(){const rows=[];function walk(m,b){const o=oracle(m,b),s=stats(m,b),p=options(m,b),v={C:s.gain,D:0};for(const q of p)v["probe_"+q.i]=oracle(q.mask,b).v+oracle(q.mask,q.one).v-q.c*s.mass;
      const id="ldt11-"+w.root+"-"+m+"-"+b,a=typeof o.a==="number"?"probe_"+o.a:o.a;
      rows.push({public:{id,root:w.root,family:w.family,world:{k,cost,gains},observed:{mask:m,bits:b},instruction:"Uniform assignment consistent with observed bits. D pays 0, C pays gains[assignment]. probe_i costs cost[i] and reveals bit i. Return action and derivation of expected continuation value. Bit 0 is least significant."},gold:{id,mass:s.mass,action:a,optimal_actions:Object.keys(v).filter(k=>v[k]===o.v),optimal_value_num:o.v,action_value_nums:v}});
      if(typeof o.a==="number"){const q=p.find(q=>q.i===o.a);walk(q.mask,b);walk(q.mask,q.one)}}
      walk(0,0);return rows}
    return {oracle,stats,samples,evaluate,trace}
  }
  const arms=["stop","all","greedy","two_step","learned","bundle","macro_lookahead"];
  function run(balanced){
    const ranges=balanced?{train:[401,48],dev:[501,24],heldout:[601,48]}:{train:[1,36],dev:[101,12],heldout:[201,32]};
    const rows=Object.fromEntries(Object.entries(ranges).map(([s,[r,n]])=>[s,Array.from({length:n},(_,i)=>{const w=world(r+i,s,balanced);return {w,e:engine(w)}})]));
    const samples=rows.train.flatMap(({e})=>e.samples()),beta=Array(8).fill(0),score=x=>1/(1+Math.exp(-Math.max(-35,Math.min(35,sum(x.map((v,i)=>v*beta[i]))))));
    for(let ep=0;ep<400;ep++){const grad=Array(8).fill(0);for(const {x,y} of samples){const d=score(x)-y;for(let j=0;j<8;j++)grad[j]+=d*x[j]}for(let j=0;j<8;j++)beta[j]-=.15*(grad[j]/samples.length+(j?0.005*beta[j]:0))}
    let best={t:0,v:-Infinity};for(let i=0;i<=20;i++){const t=i/20,v=sum(rows.dev.map(({e})=>e.evaluate("learned",score,t).value));if(v>best.v+1e-12)best={t,v}}
    function metrics(rs){const output={n:rs.length,oracle:sum(rs.map(({w,e})=>e.oracle().v/(1<<w.k)))/rs.length,oracle_continues:rs.filter(({e})=>typeof e.oracle().a==="number").length,arms:{}};
      for(const a of arms){const r=rs.map(({e})=>e.evaluate(a,score,best.t));output.arms[a]=Object.fromEntries(Object.keys(r[0]).map(k=>[k,sum(r.map(z=>z[k]))/rs.length]))}return output}
    const held=rows.heldout,by=Object.fromEntries([...new Set(held.map(({w})=>w.family))].map(f=>[f,metrics(held.filter(({w})=>w.family===f))]));
    return {results:{roots:Object.fromEntries(Object.entries(rows).map(([s,v])=>[s,v.length])),training_states:samples.length,training_continue_fraction:sum(samples.map(z=>z.y))/samples.length,threshold:best.t,weights:beta,dev:metrics(rows.dev),heldout:metrics(held),heldout_by_family:by},packets:balanced?Object.fromEntries(Object.entries(rows).map(([s,v])=>[s,v.flatMap(({e})=>e.trace())])):null}
  }
  let checks=0;for(let root=0;root<32;root++){const R=rng(root+99),w={k:2,cost:[1+R(3),1+R(3)],gains:Array.from({length:4},()=>R(13)-6)},e=engine(w);
    function enumerate(m,b){const x=[0,1,2,3].filter(x=>(x&m)===b),v=[0,sum(x.map(x=>w.gains[x]))];for(let i=0;i<2;i++)if(!(m>>i&1)){const z=m|1<<i;for(const a of enumerate(z,b))for(const c of enumerate(z,b|1<<i))v.push(a+c-w.cost[i]*x.length)}return v}
    assert(Math.max(...enumerate(0,0))===e.oracle().v);checks++}
  const pilot=run(false),next=run(true),counts=Object.fromEntries(Object.entries(next.packets).map(([s,r])=>[s,r.length]));
  const ids=Object.values(next.packets).flat().map(r=>r.public.id);assert(new Set(ids).size===ids.length);
  return {receipt:{evidence:"executed finite synthetic benchmark, exact integer utility oracle, floating-point logistic fit; no pretrained models",independent_tree_checks:checks,pilot:pilot.results,balanced:next.results,packet_counts:counts,limitations:"pilot-informed redesigned curriculum; fresh roots, deeper heldout and gated_parity absent from train/dev; known gain tables; feature scans and search computation uncharged, compare probe costs only; no real-time acceleration claim"},packets:next.packets}
}
