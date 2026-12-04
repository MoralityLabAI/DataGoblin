// BASAL-01: dependency-free CPU development fixtures.
export function basal01(config = {}) {
  const counts = config.counts || [96, 64, 64];
  const seed = config.seed ?? 20261204;
  const partitions = ["train", "dev", "public_eval"];
  const assert = (ok, msg) => { if (!ok) throw new Error(msg); };
  assert(counts.length === 3 && counts.every(n => Number.isInteger(n) && n > 0 && n <= 10000), "bad counts");
  assert(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, "bad seed");
  function rng(s) {
    let x = s >>> 0;
    return n => {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
      // Return high bits, including for power-of-two choices.
      return Math.floor(x / 4294967296 * n);
    };
  }
  function perm(n, r) {
    const a = Array.from({length:n}, (_, i) => i);
    for (let i=n-1; i>0; i--) { const j=r(i+1); [a[i],a[j]]=[a[j],a[i]]; }
    return a;
  }
  function equal(a,b) { return JSON.stringify(a) === JSON.stringify(b); }
  function sorted(a) { return a.every((x,i) => i===0 || a[i-1]<x); }
  const roots = [], examples = [];
  const emit = (root, family, observation, target, certificate, kind="exact") => {
    examples.push({schema:"basal01.oracle.v1", split:root.split, root:root.id, family,
      observation, target, certificate, label_kind:kind});
  };
  function pathOK(edges,p,s,g,len) {
    return Array.isArray(p) && p.length===len+1 && p[0]===s && p.at(-1)===g &&
      p.every((v,i)=> i===0 || edges.some(([a,b]) => a===p[i-1] && b===v));
  }
  function bfs(edges,s,g,allowed=()=>true) {
    const q=[[s]], seen=new Set([s]);
    for(let k=0;k<q.length;k++){
      const p=q[k], u=p.at(-1);
      if(u===g)return p;
      for(const [a,b] of edges)if(a===u && !seen.has(b) && allowed(a,b)){
        seen.add(b);q.push([...p,b]);
      }
    }
    return null;
  }
  // A: two local adjacent-swap policies, with passive defective agents.
  function sorting(r) {
    const n=20, init=perm(n,r), tags=perm(n,r).map(x=>x<n/2?0:1);
    const disabled=new Set(perm(n,r).slice(0,2));
    const scheduleSeed=r(0x100000000), horizon=8*n*n;
    function run(policy, faults) {
      const rr=rng(scheduleSeed), a=init.slice();
      let cluster=0, samples=0, attempts=0, swaps=0;
      for(let t=0;t<horizon;t++){
        const i=rr(n), coin=rr(4), id=a[i];
        const right=policy ? (tags[id]===1 ? coin!==0 : coin===0) : coin<2;
        const j=i+(right?1:-1);
        if(j>=0 && j<n && (!faults || !disabled.has(id))){
          attempts++;
          if((i<j && a[i]>a[j]) || (i>j && a[j]>a[i])){
            [a[i],a[j]]=[a[j],a[i]];swaps++;
          }
        }
        if(t<n*n && t%n===n-1){
          cluster+=a.slice(1).filter((v,k)=>tags[v]===tags[a[k]]).length/(n-1);samples++;
        }
      }
      assert(equal(a.slice().sort((x,y)=>x-y),Array.from({length:n},(_,i)=>i)), "sort conservation");
      return {success:Number(sorted(a)),cluster:cluster/samples,attempts,swaps};
    }
    const mixed=run(true,true), blind=run(false,true), clean=run(true,false);
    const nullRate=(n/2-1)/(n-1);
    return {mixed_sorted:mixed.success,blind_sorted:blind.success,clean_sorted:clean.success,
      mixed_cluster:mixed.cluster,blind_cluster:blind.cluster,
      paired_cluster_delta:mixed.cluster-blind.cluster,exchangeable_null:nullRate,
      mixed_attempts:mixed.attempts,blind_attempts:blind.attempts};
  }
  // B: the recurrent state is a three-bit repetition code. No external truth
  // is available to the repair map after initialization.
  function repair(root,r) {
    const bit=r(2), k=r(3), corrupted=[bit,bit,bit];
    corrupted[k]^=1;
    const repairMap=s=>Array(3).fill(Number(s.reduce((a,b)=>a+b,0)>=2));
    const output=repairMap(corrupted), bad=corrupted.slice();
    bad[(k+1)%3]^=1;
    assert(output.every(v=>v===bit), "single fault recovery");
    assert(repairMap(bad).every(v=>v!==bit), "double fault negative");
    emit(root,"B",{state:corrupted},{state:output},{initial_bit:bit,fault_index:k});
    return {repair_success:1,identity_full_state_success:Number(corrupted.every(v=>v===bit)),
      double_fault_failure:1};
  }
  // C: graph with a unique feasible path whose first edge increases a
  // specified potential. Exact path length is independently constructed.
  function detour(root,r) {
    const n=5+r(8), ids=perm(n,r), edges=ids.slice(1).map((v,i)=>[ids[i],v]);
    const start=ids[0], goal=ids.at(-1), potential=Array(n);
    ids.forEach((v,i)=>{potential[v]=i===0?1:n-1-i;});
    const p=bfs(edges,start,goal), monotone=bfs(edges,start,goal,(a,b)=>potential[b]<potential[a]);
    assert(pathOK(edges,p,start,goal,n-1), "path oracle");
    assert(potential[p[1]]>potential[start] && monotone===null, "barrier");
    assert(!pathOK(edges,[start,goal],start,goal,n-1), "negative path");
    emit(root,"C",{edges,start,goal,potential},{path:p},{optimal_edges:n-1});
    return {detour_success:1,monotone_success:0,initial_potential_increase:potential[p[1]]-potential[start]};
  }
  // D: exact Lo Shu transport, exhaustive on all distinct triples.
  function transport() {
    const magic=[8,1,6,3,5,7,4,9,2], lines=[
      [0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
    const keys=new Set(lines.map(a=>a.join(",")));
    let total=0,positive=0,identityErrors=0,errors=0;
    for(let i=0;i<9;i++)for(let j=i+1;j<9;j++)for(let k=j+1;k<9;k++){
      const geom=keys.has([i,j,k].join(",")), arith=magic[i]+magic[j]+magic[k]===15;
      total++;positive+=Number(geom);errors+=Number(geom!==arith);
      identityErrors+=Number(geom!==((i+1)+(j+1)+(k+1)===15));
    }
    assert(total===84 && positive===8 && errors===0 && identityErrors>0,"isomorphism");
    return {triples:total,wins:positive,transport_errors:errors,identity_control_errors:identityErrors};
  }
  // E: balanced latent bit with conditionally noisy emissions; recurrent
  // accumulation versus final observation. Same noise in each counterfactual.
  function evidence(root,r) {
    const errors=Array.from({length:9},()=>Number(r(4)===0));
    let history=0,last=0;
    for(const bit of [0,1]){
      const obs=errors.map(e=>e^bit);
      let state=0;
      for(const v of obs)state+=2*v-1;
      const pred=Number(state>0);
      history+=Number(pred===bit);last+=Number(obs.at(-1)===bit);
      emit(root,"E",{observations:obs},{latent_bit:bit},{noise:errors},"simulator_latent_label");
    }
    return {accumulator_accuracy:history/2,last_observation_accuracy:last/2};
  }
  // F: failed edge on the shorter route; a fixed clean policy fails.
  function reroute(root,r) {
    const ids=perm(5+r(5),r), [s,a,g,...backup]=ids;
    const clean=[[s,a],[a,g],...[s,...backup,g].slice(1).map((v,i)=>[[s,...backup,g][i],v])];
    const failed=[a,g], broken=clean.filter(e=>!equal(e,failed));
    const original=bfs(clean,s,g), p=bfs(broken,s,g);
    assert(pathOK(clean,original,s,g,2),"clean route");
    assert(pathOK(broken,p,s,g,backup.length+1),"alternate route");
    assert(!pathOK(broken,original,s,g,2),"failure negative");
    emit(root,"F",{edges:broken,start:s,goal:g},{path:p},{optimal_edges:backup.length+1});
    return {reroute_success:1,fixed_route_success:0,clean_steps:2,repaired_steps:backup.length+1};
  }
  // G: one pointer dereference per visit. Gold is taken directly from the
  // independently sampled permutation, not the recurrent solver.
  function horizon(root,r) {
    const n=24+r(16), p=perm(n,r), next=Array(n);
    p.forEach((v,i)=>{next[v]=p[(i+1)%n];});
    const targetDepth=1+r(16), expected=p[targetDepth];
    const metrics={};
    let current=p[0];const states=[current];
    for(let t=1;t<=16;t++){
      if(t<=targetDepth)current=next[current];
      states.push(current);
      if([1,2,4,8,16].includes(t))metrics["depth_"+t]=Number(current===expected);
    }
    assert(states[targetDepth]===expected && metrics.depth_16===1,"pointer oracle");
    emit(root,"G",{next,start:p[0],steps:targetDepth},{answer:expected,trace:states.slice(0,targetDepth+1)},
      {chain_prefix:p.slice(0,targetDepth+1)});
    return metrics;
  }
  // H: matched hidden-state pair; present readout is identical. A future
  // query reveals the bit. Equal-Hamming nuisance intervention is a sham.
  function hidden(root,r) {
    const nuisance=r(2), mask=r(2);
    const read=(s,query)=>query?s[0]^mask:0;
    let targetEffect=0,shamEffect=0;
    for(const bit of [0,1]){
      const s=[bit,nuisance], target=[bit^1,nuisance], sham=[bit,nuisance^1];
      assert(read(s,0)===read(target,0) && read(s,0)===read(sham,0),"protected readout");
      targetEffect+=Number(read(s,1)!==read(target,1));
      shamEffect+=Number(read(s,1)!==read(sham,1));
      emit(root,"H",{visible:0,latent:s,query_mask:mask},{future:bit^mask},
        {target_donor:target,sham_donor:sham});
    }
    return {external_bayes_error:0.5,internal_bayes_error:0,interiority_gap:0.5,
      protected_readout_changes:0,target_delayed_effect:targetEffect/2,sham_delayed_effect:shamEffect/2};
  }
  for(let si=0;si<3;si++){
    for(let i=0;i<counts[si];i++){
      const root={id:`${seed}:${si}:${i}`,split:partitions[si]};
      // Separate family streams to prevent cross-family consumption effects.
      const stream=f=>rng((seed ^ Math.imul(si+1,0x9e3779b9) ^ Math.imul(i+1,0x85ebca6b) ^
        Math.imul(f,0xc2b2ae35))>>>0);
      const metrics={A:sorting(stream(1)),B:repair(root,stream(2)),C:detour(root,stream(3)),
        E:evidence(root,stream(5)),F:reroute(root,stream(6)),G:horizon(root,stream(7)),H:hidden(root,stream(8))};
      roots.push({...root,metrics});
    }
  }
  assert(new Set(roots.map(r=>r.id)).size===roots.length,"root id collision");
  const splits={};
  for(const split of partitions){
    const rs=roots.filter(r=>r.split===split), summary={};
    for(const [family,metrics] of Object.entries(rs[0].metrics)){
      summary[family]={};
      for(const key of Object.keys(metrics)){
        summary[family][key]=rs.reduce((a,r)=>a+r.metrics[family][key],0)/rs.length;
      }
    }
    splits[split]={roots:rs.length,oracle_rows:examples.filter(r=>r.split===split).length,metrics:summary};
  }
  assert(examples.length===roots.length*8,"row cardinality");
  return {schema:"basal01.receipt.v1",seed,evidence_scope:"public synthetic development; no native model or training",
    splits, D:transport(), ...(config.rows?{roots,examples}:{})};
}

const args=process.argv.slice(2);
const options={rows:args.includes("--rows")};
const seedArg=args.find(s=>s.startsWith("--seed="));
if(seedArg)options.seed=Number(seedArg.slice(7));
const receipt=basal01(options);
if(args.includes("--check") && JSON.stringify(receipt)!==JSON.stringify(basal01(options)))throw new Error("replay mismatch");
console.log(JSON.stringify(receipt,null,2));
