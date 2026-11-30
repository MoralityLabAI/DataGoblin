// HOL-01 deterministic original synthetic curriculum generator. Node 18+.
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
function generate(perFamily=64, evalPerFamily=8, seed=20261130) {
 const sources={expansion:"https://thegamedesignforum.com/features/RD_SMW_4.html",evolution:"https://thegamedesignforum.com/features/RD_SMW_4.html",accumulation:"https://thegamedesignforum.com/features/RD_SMW_5.html",quest_cadence:"https://thegamedesignforum.com/features/reverse_design_CT_1.html",procedural_variation:"https://thegamedesignforum.com/features/RD_D2_7.html",acceleration:"https://thegamedesignforum.com/features/RD_D2_6.html",safe_checkpoints:"https://thegamedesignforum.com/features/RD_SMW_4.html",party_balance:"https://thegamedesignforum.com/features/reverse_design_ff6_1.html"};
 const families=Object.keys(sources), splits={train:[],dev:[],test:[]};
 const keys=new Set(),ids=new Set(), counts={}; let state=seed>>>0, attempts=0, checked=0;
 const rand=(a,b)=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return a+Math.floor(state/4294967296*(b-a+1));};
 const sum=a=>a.reduce((x,y)=>x+y,0), ceil=(x,y)=>Math.ceil(x/y);
 const hash=(s,h=2166136261)=>{for(let i=0;i<s.length;i++){h=Math.imul(h^s.charCodeAt(i),16777619)>>>0;}return h>>>0;};
 const hex=n=>n.toString(16).padStart(8,"0");
 const check=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error("solver disagreement: "+JSON.stringify([a,b]));};
 const join=a=>a.join(", ");
 const task=(family)=>{
  let spec,prompt,answer,explanation,method;
  if(family==="expansion"){
   const n=rand(3,7),base=rand(2,12),step=rand(1,6),budget=rand(base*n,base*n+step*n*(n-1)),cost=base*n+step*n*(n-1)/2;
   const maxStep=Math.floor(2*(budget-base*n)/(n*(n-1)));
   const feasible=cost<=budget;
   let brute=0;while(sum(Array.from({length:n},(_,i)=>base+i*(brute+1)))<=budget)brute++;
   check(maxStep,brute);check(feasible,sum(Array.from({length:n},(_,i)=>base+i*step))<=budget);
   spec={n,base,step,budget};answer={total_cost:cost,feasible,max_feasible_step:maxStep};
   prompt=`An abstract obstacle course has ${n} stations. Station i costs ${base} + ${step}i energy for i=0 through ${n-1}. The whole course has a budget of ${budget} energy. Compute total cost, feasibility, and the largest nonnegative integer slope that would keep this same course feasible.`;
   explanation=`The station costs are ${join(Array.from({length:n},(_,i)=>base+i*step))}. Summing gives ${cost}. The feasibility comparison is ${cost} <= ${budget}, which is ${feasible}. For a replacement slope s, total cost is ${base*n} + ${n*(n-1)/2}s. The budget therefore permits s <= ${maxStep} among integers. Slope ${maxStep+1} exceeds the budget.`;
   method="arithmetic_series_vs_explicit_summation";
  } else if(family==="evolution"){
   const n=rand(4,6), edges=[];for(let i=0;i<n-1;i++)for(let j=i+1;j<n;j++){if(j===i+1||rand(0,2)!==0)edges.push([i,j,rand(1,15)]);}
   const ix=rand(0,edges.length-1), delta=rand(2,12), revised=edges.map((e,i)=>i===ix?[e[0],e[1],e[2]+delta]:e);
   function dp(es){const d=Array(n).fill(Infinity);d[0]=0;for(let i=0;i<n;i++)for(const [u,v,w] of es)if(u===i)d[v]=Math.min(d[v],d[u]+w);return d[n-1];}
   function enumerate(es,node=0,cost=0){if(node===n-1)return cost;return Math.min(...es.filter(e=>e[0]===node).map(e=>enumerate(es,e[1],cost+e[2])));}
   const a=dp(edges),b=dp(revised);check(a,enumerate(edges));check(b,enumerate(revised));
   spec={n,edges,changed_edge:ix,delta};answer={original_minimum:a,revised_minimum:b,increase:b-a};
   prompt=`An exploration course is a directed acyclic network with nodes 0 through ${n-1}. Edge triples [from,to,cost] are ${JSON.stringify(edges)}. Start at 0 and finish at ${n-1}. In a new variant only edge ${edges[ix][0]} to ${edges[ix][1]} increases its cost by ${delta}. Find both optimal route costs and the change.`;
   explanation=`Compute minimum cost to each node in increasing node order, relaxing each incoming edge. This yields original goal cost ${a}. Repeating the same recurrence after the modified edge gives ${b}. The difference is ${b-a}. All edges go forward, so the recurrence considers every possible route and cannot omit a cheaper cyclic path.`;
   method="dag_dynamic_programming_vs_all_paths";
  } else if(family==="accumulation"){
   const p=rand(2,17),q=rand(2,19),a=rand(0,p-1),b=rand(0,q-1),horizon=rand(15,110);
   const legal=[];for(let t=0;t<=horizon;t++)if(t%p===a&&t%q===b)legal.push(t);
   const alt=[];for(let t=a;t<=horizon;t+=p)if((t-b)%q===0)alt.push(t);check(legal,alt);
   spec={p,q,a,b,horizon};answer={earliest:legal[0]??null,count:legal.length};
   prompt=`Two independent gates must be open at the same integer tick. Gate A opens when t mod ${p} = ${a}; gate B opens when t mod ${q} = ${b}. The allowed interval is 0 through ${horizon}, inclusive. Find the earliest simultaneous opening, or null if none, and count all simultaneous openings.`;
   explanation=`Restrict candidates to ticks ${a}+${p}k in the allowed interval and retain only those with remainder ${b} modulo ${q}. The surviving ticks are ${legal.length?join(legal):"none"}. The first is ${legal[0]??"null"} and the count is ${legal.length}. A valid tick must satisfy both conditions at once.`;
   method="full_time_scan_vs_residue_progression";
  } else if(family==="quest_cadence"){
   const n=rand(4,7),prereq=Array.from({length:n},(_,i)=>Array.from({length:i},(_,j)=>j).filter(()=>rand(0,2)===0));
   const masks=prereq.map(a=>a.reduce((m,x)=>m|(1<<x),0)),all=(1<<n)-1,dp=Array(1<<n).fill(0);dp[0]=1;
   for(let m=0;m<=all;m++)for(let i=0;i<n;i++)if(!(m&(1<<i))&&(m&masks[i])===masks[i])dp[m|(1<<i)]+=dp[m];
   function count(remaining,order){if(!remaining.length)return 1;let ans=0;for(const i of remaining)if(prereq[i].every(x=>order.includes(x)))ans+=count(remaining.filter(x=>x!==i),[...order,i]);return ans;}
   const legal=count(Array.from({length:n},(_,i)=>i),[]);check(dp[all],legal);
   spec={prereq};answer={valid_orders:legal};
   prompt=`A campaign has ${n} tasks numbered 0 through ${n-1}. Prerequisites for each task in order are ${JSON.stringify(prereq)}. A task can be completed exactly once and only after every prerequisite. Count all legal orders that complete the whole campaign.`;
   explanation=`Use a completed-task subset M as the state. Start with one way to reach the empty set. For each reachable subset, add its count to every state obtained by completing an available task. Availability requires all of its prerequisites to be in M. The full subset has ${legal} orderings. Every legal ordering has one unique sequence of subset transitions.`;
   method="subset_dynamic_programming_vs_recursive_order_enumeration";
  } else if(family==="procedural_variation"){
   const counts=[rand(1,12),rand(1,12),rand(1,12),rand(1,12)],n=sum(counts),banA=rand(0,2),banB=rand(banA+1,3);
   let good=0;for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)if(i!==banA||j!==banB)good+=counts[i]*counts[j];
   const deck=counts.flatMap((c,i)=>Array(c).fill(i));let brute=0;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){const a=Math.min(deck[i],deck[j]),b=Math.max(deck[i],deck[j]);if(a!==b&&(a!==banA||b!==banB))brute++;}
   check(good,brute);const total=n*(n-1)/2;
   spec={counts,forbidden_pair:[banA,banB]};answer={valid_pairs:good,total_pairs:total,probability_fraction:[good,total]};
   prompt=`A procedural encounter generator draws two distinct physical tiles uniformly without replacement from four types numbered 0-3, with inventories ${JSON.stringify(counts)}. A legal pair must have different types and cannot combine types ${banA} and ${banB}. Count valid unordered pairs, total unordered pairs, and give the exact acceptance probability as an unreduced fraction.`;
   explanation=`There are ${n} physical tiles and ${total} possible unordered pairs. For each legal type pair i,j, multiply their inventory counts and sum, excluding the forbidden pair and equal-type draws. This gives ${good} legal pairs. The acceptance probability is ${good}/${total}. Counting physical tiles rather than type labels accounts for the unequal inventories.`;
   method="type_pair_products_vs_physical_tile_enumeration";
  } else if(family==="acceleration"){
   const target=rand(20,220),slow=rand(1,9),fast=slow+rand(1,12),setup=rand(1,16);
   const baseline=ceil(target,slow),immediate=setup+ceil(target,fast);
   let best=baseline;for(let t=0;t<baseline;t++)best=Math.min(best,t+setup+ceil(Math.max(0,target-t*slow),fast));check(best,Math.min(baseline,immediate));
   const dt=Array(target+1).fill(0),du=Array(target+1).fill(0);for(let rem=1;rem<=target;rem++){du[rem]=1+du[Math.max(0,rem-fast)];dt[rem]=Math.min(1+dt[Math.max(0,rem-slow)],setup+du[rem]);}check(best,dt[target]);
   spec={target,slow,fast,setup};answer={without_upgrade:baseline,upgrade_immediately:immediate,optimal_ticks:best,savings:baseline-best};
   prompt=`A player needs ${target} progress points. Ordinary play earns ${slow} points per tick. An optional permanent upgrade costs ${setup} whole ticks with zero progress, then earns ${fast} points per tick. It can be bought once at any time and there are no other constraints. Find completion time without upgrading, time if upgrading immediately, the optimum over all policies and time saved.`;
   explanation=`Ordinary play takes ceil(${target}/${slow}) = ${baseline} ticks. Immediate investment takes ${setup} + ceil(${target}/${fast}) = ${immediate}. Since the upgraded rate is faster and setup cost is fixed, moving any ordinary earning ticks after the upgrade cannot reduce progress at a fixed horizon. Thus an optimal policy either upgrades immediately or never upgrades. The minimum is ${best}, saving ${baseline-best} ticks.`;
   method="closed_form_vs_switch_time_enumeration_and_state_dp";
  } else if(family==="safe_checkpoints"){
   const n=rand(4,8),costs=Array.from({length:n},()=>rand(1,22)),prefix=costs.map((_,i)=>sum(costs.slice(0,i+1))),total=sum(costs);
   const candidates=prefix.slice(0,-1).map((p,i)=>[i+1,Math.max(p,total-p)]),min=Math.min(...candidates.map(x=>x[1])),cuts=candidates.filter(x=>x[1]===min).map(x=>x[0]);
   function feasible(cap,cut){let e=cap;for(let i=0;i<n;i++){if(i===cut)e=cap;e-=costs[i];if(e<0)return false;}return true;}
   let brute=0;while(!Array.from({length:n-1},(_,i)=>i+1).some(c=>feasible(brute,c)))brute++;check(min,brute);check(cuts,Array.from({length:n-1},(_,i)=>i+1).filter(c=>feasible(min,c)));
   spec={costs};answer={minimum_capacity:min,optimal_checkpoint_after:cuts};
   prompt=`A linear expedition has energy costs ${JSON.stringify(costs)}. One checkpoint must be placed after a station other than the last. It restores energy to full capacity, and all costs must be paid without energy becoming negative. Find the smallest possible capacity and every checkpoint position attaining it, numbering stations from 1.`;
   explanation=`For a checkpoint after station k, capacity must cover both the sum up to k and the remaining sum. The required capacity for each legal k is ${JSON.stringify(candidates)} (position, capacity). Minimizing these maxima gives ${min}, achieved after station(s) ${join(cuts)}. A lower capacity fails on at least one segment for every checkpoint position.`;
   method="prefix_minimax_vs_capacity_simulation";
  } else if(family==="party_balance"){
   const n=rand(4,7),skills=Array.from({length:n},()=>[rand(0,7),rand(0,7),rand(0,7)]),cost=Array.from({length:n},()=>rand(1,13)),need=Array.from({length:3},()=>rand(3,12));
   const valid=[];for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(need.every((r,k)=>skills[i][k]+skills[j][k]>=r))valid.push([i,j,cost[i]+cost[j]]);
   const min=valid.length?Math.min(...valid.map(x=>x[2])):null,pairs=valid.filter(x=>x[2]===min).map(x=>x.slice(0,2));
   let alt=[];for(let mask=0;mask<(1<<n);mask++){const ix=Array.from({length:n},(_,i)=>i).filter(i=>mask&(1<<i));if(ix.length===2&&need.every((r,k)=>sum(ix.map(i=>skills[i][k]))>=r))alt.push([ix,sum(ix.map(i=>cost[i]))]);}
   const best=alt.length?Math.min(...alt.map(x=>x[1])):null;check(min,best);check(valid.length,alt.length);check(pairs.map(x=>JSON.stringify(x)).sort(),alt.filter(x=>x[1]===best).map(x=>JSON.stringify(x[0])).sort());
   spec={skills,cost,need};answer={feasible_pairs:valid.length,minimum_cost:min,optimal_pairs:pairs};
   prompt=`An expedition needs exactly two different crew members. Member skill triples are ${JSON.stringify(skills)} and corresponding costs are ${JSON.stringify(cost)}. Combined skills are additive, and minimum required skills are ${JSON.stringify(need)} componentwise. Members are numbered from 0. Count feasible pairs, find the minimum cost, and list all optimal pairs. Return null for cost if infeasible.`;
   explanation=`Evaluate each of the ${n*(n-1)/2} unordered pairs, checking all three resource constraints. The feasible pairs with their costs are ${valid.length?JSON.stringify(valid):"none"}. Thus the feasible count is ${valid.length}, the minimum cost is ${min===null?"null":min}, and the optimum pair list is ${JSON.stringify(pairs)}.`;
   method="pair_search_vs_subset_mask_enumeration";
  } else throw Error("unknown family");
  checked++;
  return {spec,prompt,answer,explanation,method};
 };
 for(const f of families){
  counts[f]={train:0,dev:0,test:0};
  while(counts[f].train<perFamily||counts[f].dev<evalPerFamily||counts[f].test<evalPerFamily){
   if(++attempts>10000000)throw Error("generation cap exceeded");
   const t=task(f),key=JSON.stringify([f,t.spec]);if(keys.has(key))continue;
   keys.add(key);const h=hash(key),bucket=h%10,split=bucket<8?"train":bucket===8?"dev":"test",target=split==="train"?perFamily:evalPerFamily;
   if(counts[f][split]>=target)continue;
   const id="hol01-"+f+"-"+hex(h)+hex(hash(key,0x9e3779b9));if(ids.has(id))throw Error("root id collision");ids.add(id);
   counts[f][split]++;
   const text=t.prompt+"\n\nSolution: "+t.explanation+"\n\nFinal answer: "+JSON.stringify(t.answer);
   splits[split].push({schema:"aleph.hol01.v1",root_id:id,family:f,split,source_inspiration:sources[f],rights:"original_synthetic",verification:"exact_two_algorithm_agreement",verifier:t.method,spec:t.spec,answer:t.answer,text});
  }
 }
 return {splits,counts,attempts,checked,seed};
}
const arg=(name,fallback)=>{const i=process.argv.indexOf(name);return i>=0?process.argv[i+1]:fallback;};
const out=arg('--out','hol01-out'),n=Number(arg('--per-family',64)),e=Number(arg('--eval-per-family',8)),seed=Number(arg('--seed',20261130));
if(!Number.isSafeInteger(n)||n<1||!Number.isSafeInteger(e)||e<0||!Number.isSafeInteger(seed))throw Error('invalid generator args');
const result=generate(n,e,seed);mkdirSync(out,{recursive:true});
const write=(split)=>{let shard=[],bytes=0,i=0;function flush(){if(!shard.length)return;writeFileSync(join(out,`${split}-${String(i++).padStart(4,'0')}.jsonl`),shard.join(''));shard=[];bytes=0;}for(const row of result.splits[split]){const line=JSON.stringify(row)+'\n',b=Buffer.byteLength(line);if(b>100000000)throw Error('oversize row');if(bytes+b>100000000)flush();shard.push(line);bytes+=b;}flush();};
write('train');if(process.argv.includes('--include-eval')){write('dev');write('test');}
writeFileSync(join(out,'receipt.json'),JSON.stringify({counts:result.counts,attempts:result.attempts,checked:result.checked,seed:result.seed,train_text_characters:result.splits.train.reduce((n,r)=>n+r.text.length,0),train_text_whitespace_words:result.splits.train.reduce((n,r)=>n+r.text.trim().split(/\s+/).length,0),aleph_tokens:null},null,2)+'\n');
