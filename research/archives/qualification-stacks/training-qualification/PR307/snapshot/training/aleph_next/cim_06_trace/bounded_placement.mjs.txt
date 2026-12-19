// CIM-12 deterministic bounded-regret weight-cache model. Node >=18, no dependencies.
function cim12(){
  const MIB=1048576, SEEDS=[12001,12002,12003], CAL=[11901,11902], BUDGETS=[256,512,768,1024,1536];
  const REGIMES=["stationary","alternating","burst","rare_return"];
  const ARM_SPECS=[["lru",null,0],["sticky",null,0],["guarded",null,0],["bound0",0,0],["bound5",5,0],["bound10",10,0],["boundAdd",0,53477376]];
  const CANDIDATES=["frozen","current","rolling","sticky","retain"];
  const assert=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
  function random(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return Math.floor((x>>>0)/4294967296*n)}}
  function geometry(){
    const d=2048,vocab=49152,head=128,kv=4,sizes=[],sequences=[],mat=n=>Math.ceil(n/2)+2*Math.ceil(n/64);
    for(let bank=0;bank<3;bank++){
      const add=n=>{const id=sizes.length;sizes.push(n);return id};
      const embed=add(mat(d*vocab)),blocks=[];
      for(let b=0;b<14;b++){
        const ff=b>=1&&b<=10?8960:8192;
        blocks.push([add(4*d),add(mat(d*d)),add(mat(d*kv*head)),add(mat(d*kv*head)),add(mat(d*d)),
          add(4*d),add(mat(d*ff)),add(mat(d*ff)),add(mat(d*ff))]);
      }
      const norm=add(4*d),bankSeq={};
      for(const depth of [1,2,4]){
        const word=[0];for(let r=0;r<depth;r++)for(let j=1;j<=10;j++)word.push(j);
        word.push(11,12,13);bankSeq[depth]=[embed,...word.flatMap(j=>blocks[j]),norm,embed];
      }
      assert(sum(sizes.slice(bank*128,(bank+1)*128))===531111936,"geometry");
      sequences.push(bankSeq);
    }
    assert(sizes.length===384&&Math.max(...sizes)===53477376,"geometry max tensor");return {sizes,sequences};
  }
  const geo=geometry();
  function compile(req,live=0,read=0,write=0,extra={}){
    const counts=new Map();for(const k of req)counts.set(k,(counts.get(k)||0)+1);
    return {req,counts,live,read,write,...extra};
  }
  function workload(regime,seed){
    const r=random(seed),events=[],active=new Map();
    for(let wave=0;wave<3;wave++){
      let banks;
      if(regime==="stationary")banks=[0];
      else if(regime==="alternating")banks=[0,1];
      else if(regime==="burst")banks=wave===0?[0,0]:wave===1?[1,1,2]:[2,0,2];
      else banks=wave===0?[0,1]:wave===1?[1,2,1]:[0,2,1];
      const specs=banks.map((bank,i)=>({id:wave+":"+i,bank,depth:[1,2,4][r(3)],
        prompt:[128,256,512][r(3)],steps:[8,12,16][r(3)]}));
      let left=sum(specs.map(s=>s.steps)),cursor=0;const done=specs.map(()=>0);
      while(left){
        const available=specs.map((s,i)=>i).filter(i=>done[i]<specs[i].steps);let i;
        if(regime==="burst")i=available[Math.floor(cursor/4)%available.length];
        else if(regime==="rare_return"){
          const weights=available.map(j=>specs[j].bank===0?1:4);let ticket=r(sum(weights));i=available[0];
          for(let k=0;k<available.length;k++){if(ticket<weights[k]){i=available[k];break}ticket-=weights[k]}
        }else i=available[cursor%available.length];
        cursor++;const s=specs[i],t=done[i]++,prefix=s.prompt+t,per=(4+10*s.depth)*2048,
          read=prefix*per,write=(t===0?s.prompt:1)*per;
        active.set(s.id,read);
        events.push(compile(geo.sequences[s.bank][s.depth],sum([...active.values()]),read,write,
          {session:s.id,bank:s.bank,depth:s.depth,prefix,append:t===0?s.prompt:1}));
        if(done[i]===s.steps)active.delete(s.id);left--;
      }assert(active.size===0,"session release");
    }return events;
  }
  function mergeCounts(events){const c=new Map();for(const e of events)for(const [k,n] of e.counts)c.set(k,(c.get(k)||0)+n);return c}
  const occupied=(s,sizes)=>sum([...s].map(k=>sizes[k]));
  function packed(sizes,scores,cap,resident,bonus=0,retain=false){
    const s=new Set();
    if(retain)for(const k of resident){assert(sizes[k]<=cap,"retain capacity");s.add(k);cap-=sizes[k]}
    const keys=[...scores.keys()].sort((a,b)=>(scores.get(b)+bonus*Number(resident.has(b)))-
      (scores.get(a)+bonus*Number(resident.has(a)))||sizes[b]-sizes[a]||a-b);
    for(const k of keys)if(!s.has(k)&&sizes[k]<=cap){s.add(k);cap-=sizes[k]}return s;
  }
  function trim(s,sizes,cap){let used=occupied(s,sizes),discard=0;while(used>cap){let k=s.values().next().value;s.delete(k);used-=sizes[k];discard+=sizes[k]}return discard}
  function move(s,sizes,cap,req,pins=null){
    let used=occupied(s,sizes),discard=0,miss=0,peak=used,loads=[];
    if(pins!==null)for(const k of s)if(!pins.has(k)){s.delete(k);used-=sizes[k];discard+=sizes[k]}
    assert(used<=cap,"initial cap");
    for(const k of req){
      const n=sizes[k];assert(n>0,"tensor");
      if(s.has(k)){s.delete(k);s.add(k);continue}
      miss+=n;loads.push(k);if(n>cap||(pins!==null&&!pins.has(k)))continue;
      while(used+n>cap){const old=s.values().next().value;s.delete(old);used-=sizes[old];discard+=sizes[old]}
      s.add(k);used+=n;peak=Math.max(peak,used);
    }
    assert(peak<=cap&&used===occupied(s,sizes),"move occupancy");return {miss,discard,peak,loads};
  }
  function staticCost(counts,sizes,pins,resident){let total=0;for(const [k,n] of counts)total+=sizes[k]*(pins.has(k)?Number(!resident.has(k)):n);return total}
  function forecastLRU(s,sizes,cap,forecast){let total=0,now=0;const q=new Set(s);
    for(let i=0;i<forecast.length;i++){const m=move(q,sizes,cap,forecast[i].req);total+=m.miss;if(i===0)now=m.miss}
    return {total,now};
  }
  function proposal(sizes,current,history,cal,cap,resident,forecast,fc,lr){
    const roll=mergeCounts([current,...history.slice(-8)]);let best=null;
    for(const name of CANDIDATES){
      const scores=name==="frozen"?cal:name==="current"?current.counts:roll;
      const pins=packed(sizes,scores,cap,resident,name==="sticky"?2:0,name==="retain");
      const now=staticCost(current.counts,sizes,pins,resident),projected=staticCost(fc,sizes,pins,resident);
      const discard=sum([...resident].filter(k=>!pins.has(k)).map(k=>sizes[k]));
      const hurdle=Math.max(1,Math.ceil(discard/4));
      if(now<=lr.now&&lr.total-projected>=hurdle&&(!best||projected<best.projected||
          (projected===best.projected&&discard<best.discard)))best={name,pins,now,projected,discard};
    }return best??{name:"lru",pins:null,now:lr.now,projected:lr.total,discard:0};
  }
  function debt(actual,ref,sizes){return sum([...ref].filter(k=>!actual.has(k)).map(k=>sizes[k]))}
  function limit(lru,eps,B){
    const product=(100+eps)*lru;
    assert(Number.isSafeInteger(product)&&Number.isSafeInteger(B),"exact integer budget");
    const result=Math.floor(product/100)+B;assert(Number.isSafeInteger(result),"budget overflow");return result;
  }
  function sync(actual,ref,sizes,cap){
    // Real data transfer: discard extras, fetch missing reference tensors, then restore metadata order.
    const loads=[],extras=[...actual].filter(k=>!ref.has(k));
    let discard=sum(extras.map(k=>sizes[k])),peak=occupied(actual,sizes);
    assert(peak<=cap&&occupied(ref,sizes)<=cap,"prior boundary capacity");
    for(const k of extras)actual.delete(k);
    for(const k of ref)if(!actual.has(k)){loads.push(k);actual.add(k);peak=Math.max(peak,occupied(actual,sizes));assert(peak<=cap,"sync cap")}
    assert(actual.size===ref.size&&[...ref].every(k=>actual.has(k)),"sync set");
    actual.clear();for(const k of ref)actual.add(k);return {miss:sum(loads.map(k=>sizes[k])),discard,peak,loads};
  }
  function replay(events,sizes,budget,arm,eps,B,cal,mode,withLedger=false,forceSyncAt=-1){
    const a=new Set(),ref=new Set(),seen=new Set(),history=[],decisions={},ledger=[];
    let A=0,L=0,weight=0,kvRead=0,kvWrite=0,recovery=0,reloads=0,cold=0,discard=0,peak=0,
      forced=0,checks=0,maxDebt=0,maxOver=0,maxBoundOver=0,oldCap=budget,oldKV=0,forecastCount=0,minSlack=Infinity;
    const account=loads=>{for(const k of loads){if(seen.has(k))reloads+=sizes[k];else{seen.add(k);cold+=sizes[k]}}};
    for(let t=0;t<events.length;t++){
      const e=events[t],kv=mode==="resident"?e.live:0,cap=budget-kv;
      assert(cap>=0,"KV feasible");const kvR=mode==="stream"?e.read:0,kvW=mode==="stream"?e.write:0,kvCost=kvR+kvW;
      const oldRef=new Set(ref),oldDebt=debt(a,oldRef,sizes);
      if(eps!==null)assert(A+oldDebt<=limit(L,eps,B),"prior invariant");
      trim(ref,sizes,cap);const lm=move(ref,sizes,cap,e.req);L+=lm.miss+kvCost;
      let actual=new Set(a),shrink=trim(actual,sizes,cap),m,name,syncM=null;
      if(arm==="lru"){m=move(actual,sizes,cap,e.req);name="lru"}
      else if(arm==="sticky"){const pins=packed(sizes,mergeCounts([e,...history]),cap,actual,2);m=move(actual,sizes,cap,e.req,pins);name="sticky"}
      else{
        const forecast=[e,...history.slice(-4)],fc=mergeCounts(forecast),lr=forecastLRU(actual,sizes,cap,forecast);
        const prop=proposal(sizes,e,history,cal,cap,actual,forecast,fc,lr);
        forecastCount+=6;
        if(eps===null){m=move(actual,sizes,cap,e.req,prop.pins);name=prop.name;assert(m.miss===prop.now&&m.miss<=lr.now,"prior guard parity")}
        else{
          const retain=packed(sizes,mergeCounts([e,...history]),cap,actual,0,true);
          const plans=[prop,{name:"lru",pins:null,now:lr.now,projected:lr.total},
            {name:"retain",pins:retain,now:staticCost(e.counts,sizes,retain,actual),projected:staticCost(fc,sizes,retain,actual)}];
          let best=null;
          for(let i=0;i<plans.length;i++){
            const plan=plans[i],next=new Set(actual),mv=move(next,sizes,cap,e.req,plan.pins),d=debt(next,ref,sizes);
            assert(mv.miss===plan.now,"forecast immediate parity");checks++;
            if(A+mv.miss+kvCost+d>limit(L,eps,B))continue;
            const score=[plan.projected,mv.miss,d,i];
            if(!best||score.some((v,j)=>v<best.score[j]&&score.slice(0,j).every((x,k)=>x===best.score[k]))){
              best={score,next,mv,name:plan.name}
            }
          }forecastCount+=3;
          if(best&&t!==forceSyncAt){actual=best.next;m=best.mv;name=best.name}
          else{
            // Fall back BEFORE the new KV reservation: restore old shadow under old cap.
            actual=new Set(a);syncM=sync(actual,oldRef,sizes,oldCap);assert(syncM.miss===oldDebt,"paid recovery");
            shrink=trim(actual,sizes,cap);m=move(actual,sizes,cap,e.req);name="sync_lru";forced++;
            assert(m.miss===lm.miss&&JSON.stringify([...actual])===JSON.stringify([...ref]),"constructive fallback");
            assert(A+syncM.miss+m.miss+kvCost<=limit(L,eps,B),"fallback bound");
          }
        }
      }
      if(syncM){
        account(syncM.loads);recovery+=syncM.miss;discard+=syncM.discard;peak=Math.max(peak,syncM.peak+oldKV);
      }
      account(m.loads);weight+=m.miss;discard+=shrink+m.discard;kvRead+=kvR;kvWrite+=kvW;
      A+=m.miss+kvCost+(syncM?.miss??0);a.clear();for(const k of actual)a.add(k);
      const D=debt(a,ref,sizes);maxDebt=Math.max(maxDebt,D);peak=Math.max(peak,m.peak+kv);
      assert(peak<=budget&&occupied(a,sizes)<=cap,"physical capacity");
      if(eps!==null){const slack=limit(L,eps,B)-A-D;minSlack=Math.min(minSlack,slack);assert(slack>=0,"prefix bound")}
      if(L){maxOver=Math.max(maxOver,A/L-1);maxBoundOver=Math.max(maxBoundOver,(A+D)/L-1)}
      decisions[name]=(decisions[name]||0)+1;
      if(withLedger)ledger.push([A,L,D,syncM?.miss??0,m.miss,kvCost,name,[...a],[...ref]]);
      history.push(e);if(history.length>8)history.shift();oldCap=cap;oldKV=kv;
    }
    const finalDebt=debt(a,ref,sizes);
    assert(A===weight+recovery+kvRead+kvWrite&&weight+recovery===cold+reloads,"total conservation");
    assert(cold===sum([...seen].map(k=>sizes[k])),"cold ledger");
    if(arm==="lru")assert(A===L&&finalDebt===0,"reference parity");
    return {external:A,reference:L,demandWeight:weight,recovery,cold,reloads,discard,kvRead,kvWrite,peak,
      forced,checks,maxDebt,finalDebt,maxPrefixRegression:maxOver,maxDebtInclusiveRegression:maxBoundOver,
      minSlack:eps===null?null:minSlack,decisions,forecastCount,...(withLedger?{ledger}:{})};
  }
  function tests(){
    let tiny=0,prefix=0,boundaries=0,forced=0,manual=0;
    const sizes=[1,2,3],cal=new Map([[0,2],[1,1],[2,3]]);
    for(let w=0;w<81;w++){
      const word=Array.from({length:4},(_,i)=>Math.floor(w/3**i)%3);
      for(let cw=0;cw<81;cw++){
        const capacities=Array.from({length:4},(_,i)=>[0,2,4][Math.floor(cw/3**i)%3]);
        const events=word.map((k,i)=>compile([k],4-capacities[i]));
        for(const [arm,eps,B] of [["bound0",0,0],["bound5",5,0],["bound10",10,0],["boundAdd",0,3]]){
          const r=replay(events,sizes,4,arm,eps,B,cal,"resident",true);
          const short=replay(events.slice(0,2),sizes,4,arm,eps,B,cal,"resident",true);
          assert(JSON.stringify(r.ledger.slice(0,2))===JSON.stringify(short.ledger),"prefix");
          assert(r.ledger.every(([A,L,D])=>A+D<=Math.floor((100+eps)*L/100)+B),"direct audit");
          prefix++;boundaries+=4;forced+=r.forced;
        }tiny++;
      }
    }
    // Constructive adversarial restore: old cap 3, actual holds b (2), ref holds a (1) and b (2).
    // New cap 1 forces b out. Sync must occur before contraction, then exact reference ordering is restored.
    const a=new Set([1]),ref=new Set([0,1]);const r=sync(a,ref,sizes,3);
    assert(r.miss===1&&r.peak===3&&JSON.stringify([...a])==="[0,1]","explicit paid sync");
    trim(a,sizes,1);trim(ref,sizes,1);const x=move(a,sizes,1,[0]),y=move(ref,sizes,1,[0]);
    assert(x.miss===y.miss&&JSON.stringify([...a])===JSON.stringify([...ref]),"shrink parity");manual++;
    const a2=new Set([2]),ref2=new Set([0,1]);const s=sync(a2,ref2,sizes,3);
    assert(s.miss===3&&s.discard===3&&occupied(a2,sizes)===3,"all missing restore");manual++;
    // Integer-rounding and budget monotonicity.
    for(let i=0;i<101;i++){assert(limit(i,5,0)===i+Math.floor(i/20)&&limit(i+1,5,0)>=limit(i,5,0),"budget floor");manual++}
    // Deliberately reject all feasible proposals at a boundary with positive debt.
    // The preceding actual and shadow states are obtained by the normal policy.
    const forcedEvents=[1,0,0,0].map((k,i)=>compile([k],4-[2,2,0,0][i]));
    const injected=replay(forcedEvents,sizes,4,"boundAdd",0,3,cal,"resident",true,2);
    assert(injected.ledger[1][2]===1&&injected.ledger[2][3]===1&&
      injected.ledger[2][6]==="sync_lru"&&injected.forced===1&&injected.recovery===1,"forced real restore");
    assert(injected.ledger.every(([A,L,D])=>A+D<=L+3),"forced prefix bound");
    // Enumerate every ordered subset of three tensors as a possible prior cache.
    const orders=[[]];function permute(prefix,left){for(const k of left){const p=[...prefix,k];orders.push(p);permute(p,left.filter(j=>j!==k))}}
    permute([],[0,1,2]);
    let fallbackTransitions=0;
    for(const priorCap of [0,2,4,6])for(const nextCap of [0,2,4,6]){
      for(const aOrder of orders)for(const rOrder of orders){
        if(sum(aOrder.map(k=>sizes[k]))>priorCap||sum(rOrder.map(k=>sizes[k]))>priorCap)continue;
        for(const k of [0,1,2]){
          const a=new Set(aOrder),r=new Set(rOrder);
          const d=sum(rOrder.filter(j=>!aOrder.includes(j)).map(j=>sizes[j]));
          const paid=sync(a,r,sizes,priorCap);
          assert(paid.miss===d&&paid.peak<=priorCap,"explicit fallback debt");
          trim(a,sizes,nextCap);trim(r,sizes,nextCap);
          const x=move(a,sizes,nextCap,[k]),y=move(r,sizes,nextCap,[k]);
          assert(x.miss===y.miss&&JSON.stringify([...a])===JSON.stringify([...r]),"exact fallback state");
          const oldL=20,oldA=oldL-d;
          assert(oldA+paid.miss+x.miss<=oldL+y.miss,"zero-allowance induction");
          fallbackTransitions++;
        }
      }
    }
    return {tiny,prefix,boundaries,forced,manual,injectedForced:injected.forced,injectedRecovery:injected.recovery,fallbackTransitions};
  }
  function run(){
    const checks=tests(),rows=[];
    for(const regime of REGIMES){
      const cal=mergeCounts(CAL.flatMap(seed=>workload(regime,seed)));
      for(const seed of SEEDS){
        const events=workload(regime,seed);
        for(const budgetMiB of BUDGETS)for(const mode of ["resident","stream"]){
          const out={};for(const [arm,eps,B] of ARM_SPECS)out[arm]=replay(events,geo.sizes,budgetMiB*MIB,arm,eps,B,cal,mode);
          for(const r of Object.values(out))assert(r.reference===out.lru.external,"common independent reference");
          rows.push({regime,seed,budgetMiB,mode,steps:events.length,peakKV:Math.max(...events.map(e=>e.live)),out});
        }
      }
    }
    const compare=(p,b,subset=rows)=>{
      const ds=subset.map(r=>({row:r,delta:1-r.out[p].external/r.out[b].external}));
      const worst=ds.reduce((a,d)=>a.delta<d.delta?a:d);
      return {win:ds.filter(d=>d.delta>0).length,tie:ds.filter(d=>d.delta===0).length,loss:ds.filter(d=>d.delta<0).length,
        mean:sum(ds.map(d=>d.delta))/ds.length,worst:{delta:worst.delta,regime:worst.row.regime,seed:worst.row.seed,
          budgetMiB:worst.row.budgetMiB,mode:worst.row.mode,candidate:worst.row.out[p].external,baseline:worst.row.out[b].external}};
    };
    const summaries={};
    for(const [p,eps,B] of ARM_SPECS.slice(1)){
      const rs=rows.map(r=>r.out[p]);summaries[p]={vsLRU:compare(p,"lru"),vsGuard:compare(p,"guarded"),
        totalRecovery:sum(rs.map(r=>r.recovery)),forced:sum(rs.map(r=>r.forced)),maxPrefixRegression:Math.max(...rs.map(r=>r.maxPrefixRegression)),
        maxDebtInclusiveRegression:Math.max(...rs.map(r=>r.maxDebtInclusiveRegression)),maxDebt:Math.max(...rs.map(r=>r.maxDebt)),
        minSlack:eps===null?null:Math.min(...rs.map(r=>r.minSlack)),checks:sum(rs.map(r=>r.checks)),forecastCount:sum(rs.map(r=>r.forecastCount)),
        meanSettledSaving:sum(rows.map(r=>1-(r.out[p].external+r.out[p].finalDebt)/r.out.lru.external))/rows.length};
    }
    const byRegime=REGIMES.flatMap(regime=>["resident","stream"].map(mode=>({regime,mode,
      bound5:compare("bound5","lru",rows.filter(r=>r.regime===regime&&r.mode===mode))})));
    assert(rows.length===120,"grid");
    return {schema:"CIM-12-v1",checks,cells:rows.length,policyReplays:rows.length*ARM_SPECS.length,
      predictionSteps:sum(rows.map(r=>r.steps))*ARM_SPECS.length,summaries,byRegime,rows};
  }
  return run();
}
console.log(JSON.stringify(cim12()));
