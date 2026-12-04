/* Exact finite campaign; Node ESM. Run via scripts/run_ldt_comp_02_10.mjs. */
export function campaign(){
  const assert=(p,m)=>{if(!p)throw Error(m||"assertion failed")};
  const gcd=(a,b)=>{a=a<0n?-a:a;b=b<0n?-b:b;while(b){[a,b]=[b,a%b]}return a||1n};
  const F=(n,d=1)=>{n=BigInt(n);d=BigInt(d);assert(d!==0n);if(d<0n){n=-n;d=-d}const g=gcd(n,d);return [n/g,d/g]};
  const plus=(a,b)=>F(a[0]*b[1]+b[0]*a[1],a[1]*b[1]), neg=a=>F(-a[0],a[1]), times=(a,b)=>F(a[0]*b[0],a[1]*b[1]), cmp=(a,b)=>a[0]*b[1]-b[0]*a[1], str=a=>a[1]===1n?String(a[0]):a.join("/");
  const zero=F(0), sum=a=>a.reduce((x,y)=>x+y,0), dot=(a,b)=>sum(a.map((x,i)=>x*b[i]));
  function* compositions(n,k){if(k===1){yield [n];return}for(let i=0;i<=n;i++)for(const t of compositions(n-i,k-1))yield [i,...t]}
  function* tuples(n,k){if(!k){yield [];return}for(let i=0;i<n;i++)for(const t of tuples(n,k-1))yield [i,...t]}
  // An action contains a common denominator, fixed cost and one row per source state:
  // rows[s] is a list of [destination, observed label, integer weight].
  function validate(g,A){for(const a of A){assert(a.rows.length===g.length&&a.den>0&&a.cost>=0);for(const r of a.rows){assert(sum(r.map(x=>x[2]))===a.den);for(const [j,o,w] of r)assert(j>=0&&j<g.length&&Number.isInteger(o)&&w>=0&&Number.isInteger(w))}}}
  function solve(g,A,b,h){
    validate(g,A);assert(sum(b)>0);
    const cache=new Map();
    function go(b,h){
      let d=0;for(const x of b)d=Number(gcd(BigInt(d),BigInt(x)));if(d>1)b=b.map(x=>x/d);
      const key=h+"|"+b.join(",");if(cache.has(key))return cache.get(key);
      const m=sum(b), gain=F(dot(b,g),m);let best=[cmp(gain,zero)>0n?gain:zero,cmp(gain,zero)>0n?"C":"D"];
      if(h)for(let t=0;t<A.length;t++){
        const a=A[t], groups=new Map();
        for(let s=0;s<g.length;s++)if(b[s])for(const [j,o,w] of a.rows[s])if(w){if(!groups.has(o))groups.set(o,Array(g.length).fill(0));groups.get(o)[j]+=b[s]*w}
        let v=F(-a.cost);
        for(const next of groups.values())v=plus(v,times(F(sum(next),m*a.den),go(next,h-1)[0]));
        if(cmp(v,best[0])>0n)best=[v,t];
      }
      cache.set(key,best);return best
    }
    return go(b,h)
  }
  // Independent alpha-vector policy-tree enumerator (no belief-state Bellman calls).
  function alpha(g,A,h){
    let v=[g.map(()=>zero),g.map(x=>F(x))];if(!h)return v;
    const prev=alpha(g,A,h-1);
    for(const a of A){
      const obs=[...new Set(a.rows.flatMap(r=>r.filter(x=>x[2]).map(x=>x[1])))].sort();
      for(const choices of tuples(prev.length,obs.length)){
        v.push(a.rows.map(r=>r.reduce((acc,[j,o,w])=>w?plus(acc,times(F(w,a.den),prev[choices[obs.indexOf(o)]][j])):acc,F(-a.cost))))
      }
    }
    return v
  }
  function alphaValue(v,b){let best=null;for(const a of v){const x=a.reduce((acc,t,i)=>plus(acc,times(t,F(b[i],sum(b)))),zero);if(best===null||cmp(x,best)>0n)best=x}return best}
  function classes(keys){const m=new Map();return keys.map(k=>{if(!m.has(k))m.set(k,m.size);return m.get(k)})}
  function rowsig(row,part){const m=new Map();for(const [j,o,w] of row)if(w){const k=o+":"+part[j];m.set(k,(m.get(k)||0)+w)}return [...m].sort((a,b)=>a[0].localeCompare(b[0]))}
  function quotient(g,A){
    let part=classes(g.map(String)), rounds=0;
    while(true){const next=classes(g.map((_,s)=>JSON.stringify([part[s],...A.map(a=>rowsig(a.rows[s],part))])));if(next.every((v,i)=>v===part[i]))break;part=next;rounds++}
    const reps=Array.from({length:Math.max(...part)+1},(_,i)=>part.indexOf(i));
    return {part,rounds,g:reps.map(s=>g[s]),A:A.map(a=>({...a,rows:reps.map(s=>rowsig(a.rows[s],part).map(([k,w])=>{const [o,j]=k.split(":").map(Number);return [j,o,w]}))}))}
  }
  const aggregate=(b,part)=>{const v=Array(Math.max(...part)+1).fill(0);b.forEach((x,i)=>v[part[i]]+=x);return v};
  function model(scale=1,noise=1){return {g:[-4,-4,4,4,-4,4].map(x=>x*scale),A:[{den:4,cost:scale,rows:[0,0,1,1,1,0].map((o,s)=>[[s,o,4-noise],[s,1-o,noise]])},{den:1,cost:scale,rows:[2,3,0,1,5,4].map(j=>[[j,0,1]])}]}}
  const counts={}, findings={};
  // 02: quotient and independent oracle.
  const m=model(), Q=quotient(m.g,m.A);assert(JSON.stringify(Q.part)==="[0,0,1,1,2,3]");
  let n=0;for(let h=0;h<=2;h++){const av=alpha(m.g,m.A,h);for(const b of compositions(3,m.g.length)){const x=solve(m.g,m.A,b,h)[0],y=solve(Q.g,Q.A,aggregate(b,Q.part),h)[0];assert(cmp(x,y)===0n&&cmp(x,alphaValue(av,b))===0n);n++}}
  counts["02_belief_horizon_triples"]=n;findings["02"]={partition:Q.part,states_before:6,states_after:4,refinement_rounds:Q.rounds};
  // 03: all deterministic pairs on three states; commutator support.
  function commute(f,g){return f.map((_,i)=>f[g[i]]===g[f[i]]?0:1)}
  let pairs=0,noncommuting=0,pointChecks=0;
  const maps=[...tuples(3,3)];for(const f of maps)for(const g of maps){const d=commute(f,g);pairs++;if(sum(d))noncommuting++;for(let i=0;i<3;i++){assert(d[i]===Number(f[g[i]]!==g[f[i]]));pointChecks++}}
  counts["03_map_pairs"]=pairs;counts["03_point_checks"]=pointChecks;findings["03"]={noncommuting_pairs:noncommuting,total_pairs:pairs,reset_then_flip:1,flip_then_reset:0};
  // 04: identical teacher/student natural traces; variable shared-edit effect.
  for(let k=0;k<=100;k++){
    const law=(z=null,a=null)=>{let out=[0,0,0,0];for(let u=0;u<2;u++)for(let s=0;s<2;s++){let zz=z===null?u:z,aa=a===null?zz:a,bb=s?zz:u;out[2*aa+bb]+=s?k:100-k}return out};
    assert(law().join()==="100,0,0,100"&&law(null,0).join()==="100,100,0,0"&&law(null,1).join()==="0,0,100,100");
    const p1=law(1),p0=law(0);assert(p1[1]+p1[3]-p0[1]-p0[3]===2*k)
  }
  counts["04_coupling_grid"]=101;findings["04"]={natural_agreement:"1",compatible_q:["0","1"],b:5,c:1,cooperation_regret_at_q0:1,defection_regret_at_q1:4};
  // 05: population identification, binary potential outcomes with consistency.
  const types=[...tuples(2,3)];
  function identify(N,monotone){const table=new Map(),T=types.filter(t=>!monotone||t[2]>=t[1]);let checked=0;
    for(const w of compositions(N,T.length)){let obs=[0,0,0,0],d=0;T.forEach(([z,y0,y1],i)=>{obs[2*z+(z?y1:y0)]+=w[i];d+=w[i]*(y1-y0)});const k=obs.join();const p=table.get(k)||[Infinity,-Infinity];p[0]=Math.min(p[0],d);p[1]=Math.max(p[1],d);table.set(k,p);checked++}
    for(const [k,[lo,hi]] of table){const [a,b,c,d]=k.split(",").map(Number);assert(lo===(monotone?0:-b-c)&&hi===a+d)}
    return {populations:checked,observable_tables:table.size}
  }
  const id=identify(6,false),mon=identify(6,true);counts["05_populations"]=id.populations+mon.populations;findings["05"]={unrestricted:id,monotone:mon,sharp_bound:"[-(p01+p10), p00+p11]"};
  // 06: parity requires complementary probes; every strict subset has zero gross information value.
  let masks=0;const parity=[];
  for(let k=2;k<=7;k++){const N=2**k,G=4*k;for(let mask=0;mask<N;mask++){const cells=new Map();for(let x=0;x<N;x++){let bits=0;for(let y=x;y;y>>=1)bits+=y&1;const key=x&mask;cells.set(key,(cells.get(key)||0)+(bits%2?G:-G))}const val=sum([...cells.values()].map(v=>Math.max(0,v)));assert(val===(mask===N-1?N*G/2:0));masks++}parity.push({depth:k,greedy:0,optimal:k,full_gross:2*k})}
  counts["06_probe_subsets"]=masks;findings["06"]=parity;
  // 08: explicit policy-conditioned predictor. Accuracy given policy action on full branch.
  const policies=[...tuples(2,2)];
  function policyValue(pi,a,M,k){const p=pi[1]?a:plus(F(1),neg(a));return plus(times(p,F(M+k*(1-pi[1]))),times(plus(F(1),neg(p)),F(k*(1-pi[0]))))}
  function policyOpt(a,M,k){let best=null,ps=[];for(const pi of policies){const v=policyValue(pi,a,M,k);if(best===null||cmp(v,best)>0n){best=v;ps=[pi]}else if(cmp(v,best)===0n)ps.push(pi)}return [best,ps]}
  let pc=0;for(let a=0;a<=10;a++)for(let M=2;M<=15;M++)for(let k=1;k<=4;k++){const acc=F(a,10),[v,ps]=policyOpt(acc,M,k);for(const pi of policies){let explicit=F(0);for(let j=0;j<10;j++){const full=Number(j<(pi[1]?a:10-a));explicit=plus(explicit,F(full*M+k*(1-pi[full]),10))}assert(cmp(explicit,policyValue(pi,acc,M,k))===0n);assert((cmp(explicit,v)===0n)===ps.some(p=>p.join()===pi.join()));pc++}}
  counts["08_policy_values"]=pc;const [pv,pp]=policyOpt(F(9,10),100,1);findings["08"]={best_value:str(pv),best_policies:pp,policy_sensitive_lottery:{p:"1/2",external_mixture:"50.5",predictor_refuses_nonpure_policy:"0.5"}};
  // 09: hard clauses, query and weighted soft truth tables. Minimum repair, no arbitrary probability.
  const bit=(mask,x)=>(mask>>x)&1;
  function repair(n,hard,query,soft,gain){
    let min=Infinity,support=[];for(let x=0;x<2**n;x++)if(bit(query,x)&&hard.every(t=>bit(t,x))){let c=sum(soft.map(([t,w])=>bit(t,x)?0:w));if(c<min){min=c;support=[x]}else if(c===min)support.push(x)}
    return support.length?{cost:min,support,lo:Math.min(...support.map(x=>gain[x])),hi:Math.max(...support.map(x=>gain[x]))}:{infeasible:true}
  }
  let repairs=0;const rg=[-3,2,5,-1];
  for(let hard=0;hard<16;hard++)for(let query=0;query<16;query++)for(let soft=0;soft<16;soft++){const ans=repair(2,[hard],query,[[soft,2]],rg);const feasible=[0,1,2,3].filter(x=>bit(hard&query,x));const sat=feasible.filter(x=>bit(soft,x));const expected=sat.length?sat:feasible;if(!expected.length)assert(ans.infeasible);else assert(ans.cost===(sat.length?0:2)&&ans.support.join()===expected.join());repairs++}
  counts["09_repair_contracts"]=repairs;findings["09"]={forced_counterpossible:repair(2,[9],3,[[12,2]],[-3,2,5,-1]),ambiguous:repair(2,[],15,[[3,1],[12,1]],rg),hard_infeasible:repair(2,[9],6,[],rg)};
  // 10: certificate pruning and conservative regret from interval bounds.
  function cert(L,U){const j=L.indexOf(Math.max(...L));return [j,Math.max(0,...U.map((u,i)=>i===j?0:u-L[j]))]}
  let cchecks=0;for(const v of tuples(5,3))for(const down of tuples(3,3))for(const up of tuples(3,3)){const L=v.map((x,i)=>x-down[i]),U=v.map((x,i)=>x+up[i]);const [j,r]=cert(L,U);assert(Math.max(...v)-v[j]<=r);for(let i=0;i<3;i++)if(U[i]<L[j])assert(v[i]<v[j]);cchecks++}
  counts["10_interval_certificates"]=cchecks;const bb=[1,0,1,0,1,1];findings["10"]={stop:str(solve(m.g,m.A,bb,0)[0]),lookahead_1:str(solve(m.g,m.A,bb,1)[0]),lookahead_2:str(solve(m.g,m.A,bb,2)[0]),certificate_example:cert([2,1,0],[3,2,4])};
  // 07: finite algebraic corroboration; Lean source shipped separately, no kernel claim.
  let alg=0;for(const v of tuples(5,3))for(const w of tuples(5,3)){const e=Math.max(...v.map((x,i)=>x-w[i]))-Math.min(...v.map((x,i)=>x-w[i]));for(let j=0;j<3;j++)if(w[j]===Math.max(...w)){assert(Math.max(...v)-v[j]<=e);alg++}}
  counts["07_regret_optimizer_checks"]=alg;
  // 48 roots, nine families; heldout includes new model/noise, map dimension, and repair variable count.
  const packets={train:[],dev:[],heldout:[]}, seen=new Set();
  function emit(split,r,f,input,question,answer){const key=f+JSON.stringify(input);assert(!seen.has(key),"duplicate semantic input "+f+" "+r);seen.add(key);packets[split].push({public:{id:"ldt02-10-"+r+"-"+f,root:r,family:f,input,question,response_contract:"Return JSON with answer and explanation; state the intervention assumptions and derive the answer. Fractions as reduced strings."},gold:{id:"ldt02-10-"+r+"-"+f,answer}})}
  for(let r=1;r<=48;r++){const s=r<=24?"train":r<=36?"dev":"heldout",scale=r+1,hold=r>36,mm=model(scale,hold?1:0),qq=quotient(mm.g,mm.A),belief=[1,1,1,1,1,2],h=hold?3:2;
    emit(s,r,"02",{...mm,belief,h},"Compute coarsest stable partition (first-appearance class labels), and exact optimal net utility with h remaining probes. Actions rows are [destination, observation, integer weight]; den is row weight sum. Probes may repeat; terminal D=0,C=gain.",[qq.part,str(solve(mm.g,mm.A,belief,h)[0])]);
    const dim=hold?4:3,f=Array(dim).fill(r%dim),gg=Array.from({length:dim},(_,i)=>(i+1)%dim);
    emit(s,r,"03",{f,g:gg,payoff:Array.from({length:dim},(_,i)=>i*scale),start:r%dim},"Return final state and payoff for f after g, then g after f.",[f[gg[r%dim]],f[gg[r%dim]]*scale,gg[f[r%dim]],gg[f[r%dim]]*scale]);
    emit(s,r,"04",{b:scale+1,c:1+Math.floor(r/8),observed:"A=B always; physical do(A) leaves B fair",model:"Z=U fair, A=Z, B=Z if S else U, S independent Bernoulli(q)"},"Return q bounds and worst-case regret of pure C then pure D.",["0","1",1+Math.floor(r/8),scale-Math.floor(r/8)]);
    const a=r+1,b=r%5,c=r%7,d=2;
    emit(s,r,"05",{counts:[a,b,c,d],monotone:hold},"Observed counts are (Z,Y)=(0,0),(0,1),(1,0),(1,1); assume consistency only, plus Y1>=Y0 if monotone true. Return sharp average effect bounds.",[str(F(hold?0:-b-c,a+b+c+d)),str(F(a+d,a+b+c+d))]);
    const k=hold?6+r%2:2+r%4,G=4*k*scale;
    emit(s,r,"06",{k,gain_magnitude:G,cost_per_bit:scale},"Uniform k hidden bits, gain is +/- magnitude by parity, each probe reveals one bit, cost as stated. Return greedy one-step net value, optimal adaptive net value.",[0,G/2-k*scale]);
    const v=[scale,-2,3],w=[scale-r%7,4,-1],err=Math.max(...v.map((x,i)=>x-w[i]))-Math.min(...v.map((x,i)=>x-w[i])),j=w.indexOf(Math.max(...w));
    emit(s,r,"07",{truth:v,estimate:w},"Return maximum contrast error, first approximate maximizing index, true regret.",[err,j,Math.max(...v)-v[j]]);
    const acc=F(6+r%5,10),M=scale*10,extra=1+r%4,[val,ps]=policyOpt(acc,M,extra);
    emit(s,r,"08",{accuracy:str(acc),M,extra},"Precommit binary policy pi=[action if empty,action if full], 1=onebox. Predictor fills with accuracy if pi[1]=1, otherwise probability 1-accuracy. Reward M if full plus extra if two-box. Return optimal expected value and all optimal policies in lexicographic order.",[str(val),ps]);
    const nv=hold?4:3,N=2**nv,hard=(1<<N)-1,query=Array.from({length:N},(_,x)=>x).filter(x=>!(x&1)).reduce((u,x)=>u|(1<<x),0),soft=[[hard^query,scale],[Math.floor(hard/3),1]],gain=Array.from({length:N},(_,x)=>x*scale-3);
    emit(s,r,"09",{n:nv,hard:[hard],query,soft,gain},"Bit x of a truth-table integer denotes truth on assignment x. Return minimum repair cost, all minimum-cost feasible assignments, and gain bounds (no probability assumption).",repair(nv,[hard],query,soft,gain));
    const L=[scale,scale-2,0],U=[scale+1,scale+2,scale+3];
    emit(s,r,"10",{L,U},"Choose first action maximizing lower utility bound; give index and certified worst-case regret bound max(0,max_other U-Lchosen).",cert(L,U))
  }
  const splitCounts=Object.fromEntries(Object.entries(packets).map(([k,v])=>[k,v.length]));assert(sum(Object.values(splitCounts))===432);
  return {receipt:{campaign:"LDT-COMP-02–10",evidence:"exact finite synthetic verification; BigInt rational arithmetic for expected values; no neural or Lean execution",counts,findings,splitCounts,unique_family_inputs:seen.size},packets}
}
