// CIM-13 transfer reservation model. Node >=18; inherited CIM-12 helpers are pinned in the report.
function cim13(){
  const MIB=1048576, SEEDS=[13001,13002,13003], CAL=[12901,12902], BUDGETS=[256,512,768,1024,1536];
  const REGIMES=["stationary","alternating","burst","rare_return"];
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

  const ARMS=["lru","bound0","loose","tight","intermittent","preempt"];
  const SCRATCH=16*MIB,RATE=32*MIB;
  function leaseFor(arm,t){
    const phase=t%7;
    const ticks=arm==="tight"?8:arm==="intermittent"?(phase===3?0:[0,1,4].includes(phase)?8:64):
      arm==="preempt"?0:arm==="bound0"?1000000000:1024;
    return {id:t,rate:RATE,ticks,setup:1,stable:arm!=="preempt"&&!(arm==="intermittent"&&phase===3)};
  }
  function reserve(actual,ref,sizes,cap,lease){
    assert(Number.isSafeInteger(cap)&&cap>=0&&occupied(actual,sizes)<=cap&&occupied(ref,sizes)<=cap,"reservation capacity");
    assert(Number.isSafeInteger(lease.rate)&&lease.rate>0&&Number.isSafeInteger(lease.ticks)&&lease.ticks>=0&&
      Number.isSafeInteger(lease.setup)&&lease.setup>=0&&typeof lease.stable==="boolean","invalid lease");
    const drop=[...actual].filter(k=>!ref.has(k)),copy=[...ref].filter(k=>!actual.has(k));
    const bytes=sum(copy.map(k=>sizes[k])),duration=sum(copy.map(k=>Math.ceil(sizes[k]/lease.rate)+lease.setup));
    const reason=bytes&&!lease.stable?"capacity_unstable":duration>lease.ticks?"insufficient_service":null;
    return {ok:reason===null,reason,bytes,duration,drop,copy,start:[...actual],target:[...ref],cap,lease:{...lease}};
  }
  function validateExecution(plan,actual,sizes,cap,service){
    // Check the contract before any eviction or copy. A revoked positive-debt lease fails closed.
    assert(plan.ok&&cap===plan.cap&&JSON.stringify([...actual])===JSON.stringify(plan.start),"stale or infeasible plan");
    assert(service.id===plan.lease.id,"stale lease generation");
    if(plan.bytes>0){
      assert(service.stable&&service.rate>=plan.lease.rate&&service.setup<=plan.lease.setup&&
        service.ticks>=plan.duration,"recovery lease revoked");
    }
    assert(occupied(actual,sizes)<=cap&&sum(plan.target.map(k=>sizes[k]))<=cap,"restore capacity");
    assert(plan.bytes===sum(plan.copy.map(k=>sizes[k])),"plan byte total");
  }
  function execute(plan,actual,sizes,cap,service,backend=null){
    validateExecution(plan,actual,sizes,cap,service);
    // Backend is optional only for the symbolic experiment; the CPU fixture uses actual buffers.
    if(backend)backend.preflight(plan);
    let peak=occupied(actual,sizes),used=peak,discard=0,bytes=0,ticks=0;
    for(const k of plan.drop){
      if(backend)backend.drop(k);
      assert(actual.delete(k),"drop identity");used-=sizes[k];discard+=sizes[k];
    }
    for(const k of plan.copy){
      assert(!actual.has(k)&&used+sizes[k]<=cap,"copy capacity");
      if(backend)backend.copy(k);
      actual.add(k);used+=sizes[k];bytes+=sizes[k];peak=Math.max(peak,used);
      ticks+=Math.ceil(sizes[k]/service.rate)+service.setup;
    }
    assert(bytes===plan.bytes&&ticks<=plan.duration&&used===sum(plan.target.map(k=>sizes[k])),"transfer ledger");
    assert(actual.size===plan.target.length&&plan.target.every(k=>actual.has(k)),"target equality");
    actual.clear();for(const k of plan.target)actual.add(k);
    return {bytes,ticks,discard,peak,loads:[...plan.copy]};
  }
  function better(x,y){
    if(!y)return true;
    for(let i=0;i<x.length;i++){if(x[i]!==y[i])return x[i]<y[i]}
    return false;
  }
  function replay13(events,sizes,budget,arm,cal,mode,scratch=SCRATCH,forceAt=-1){
    assert(ARMS.includes(arm)&&["resident","stream"].includes(mode)&&budget>=scratch,"arm");
    const a=new Set(),ref=new Set(),history=[],seen=new Set(),ledger=[];
    let A=0,L=0,cold=0,reloads=0,demand=0,recovery=0,kvBytes=0,discards=0,peak=0,forced=0;
    let reservedTicks=0,usedTicks=0,maxReserved=0,maxDebt=0,minSlack=Infinity,leaseRejected=0,byteRejected=0;
    let unstableRejected=0,serviceRejected=0,candidateChecks=0,admissions=0,reservations=0,forecastCount=0;
    let oldCap=budget-scratch,oldKV=0,prior=reserve(a,ref,sizes,oldCap,{id:-1,rate:RATE,ticks:0,setup:1,stable:false});
    const account=loads=>{for(const k of loads){if(seen.has(k))reloads+=sizes[k];else{seen.add(k);cold+=sizes[k]}}};
    for(let t=0;t<events.length;t++){
      const e=events[t],kv=mode==="resident"?e.live:0,cap=budget-scratch-kv;
      assert(cap>=0,"KV and scratch fit");
      const kvCost=mode==="stream"?e.read+e.write:0;
      assert(prior.ok&&prior.bytes===debt(a,ref,sizes)&&A+prior.bytes<=L,"prior recoverable invariant");
      trim(ref,sizes,cap);const lm=move(ref,sizes,cap,e.req);L+=lm.miss+kvCost;
      let next=new Set(a),shrink=trim(next,sizes,cap),chosen=null,paid=null,name="lru",plan=null;
      const lease=leaseFor(arm,t);
      if(arm==="lru"){
        const mv=move(next,sizes,cap,e.req);chosen=mv;plan=reserve(next,ref,sizes,cap,lease);
      }else{
        const forecast=[e,...history.slice(-4)],fc=mergeCounts(forecast),lr=forecastLRU(next,sizes,cap,forecast);
        const prop=proposal(sizes,e,history,cal,cap,next,forecast,fc,lr);
        const retain=packed(sizes,mergeCounts([e,...history]),cap,next,0,true);
        const candidates=[prop,{name:"lru",pins:null,now:lr.now,projected:lr.total},
          {name:"retain",pins:retain,now:staticCost(e.counts,sizes,retain,next),projected:staticCost(fc,sizes,retain,next)}];
        let best=null;forecastCount+=9;
        for(let i=0;i<candidates.length;i++){
          const c=candidates[i],state=new Set(next),mv=move(state,sizes,cap,e.req,c.pins);
          assert(mv.miss===c.now,"forecast parity");candidateChecks++;
          const r=reserve(state,ref,sizes,cap,lease);
          if(A+mv.miss+kvCost+r.bytes>L){byteRejected++;continue}
          if(!r.ok){leaseRejected++;unstableRejected+=Number(r.reason==="capacity_unstable");
            serviceRejected+=Number(r.reason==="insufficient_service");continue}
          const score=[c.projected,mv.miss,r.bytes,i];
          if(better(score,best?.score)){best={score,state,mv,r,name:c.name}}
        }
        if(best&&t!==forceAt){next=best.state;chosen=best.mv;plan=best.r;name=best.name;admissions++}
        else{
          // Restore under the still-valid previous lease BEFORE changing the KV reservation.
          next=new Set(a);paid=execute(prior,next,sizes,oldCap,prior.lease);
          assert(paid.bytes===prior.bytes,"actual paid debt");
          shrink=trim(next,sizes,cap);chosen=move(next,sizes,cap,e.req);name="sync_lru";forced++;
          assert(chosen.miss===lm.miss&&JSON.stringify([...next])===JSON.stringify([...ref]),"reference fallback state");
          plan=reserve(next,ref,sizes,cap,lease);assert(plan.ok&&plan.bytes===0,"fallback has zero debt");
        }
      }
      if(paid){account(paid.loads);recovery+=paid.bytes;usedTicks+=paid.ticks;discards+=paid.discard;
        peak=Math.max(peak,paid.peak+oldKV+scratch)}
      account(chosen.loads);demand+=chosen.miss;discards+=shrink+chosen.discard;kvBytes+=kvCost;
      A+=chosen.miss+kvCost+(paid?.bytes??0);
      assert(plan.ok&&plan.bytes===debt(next,ref,sizes)&&plan.duration<=lease.ticks&&A+plan.bytes<=L,"admitted boundary");
      reservedTicks+=plan.duration;maxReserved=Math.max(maxReserved,plan.duration);reservations+=Number(plan.bytes>0);
      maxDebt=Math.max(maxDebt,plan.bytes);minSlack=Math.min(minSlack,L-A-plan.bytes);
      peak=Math.max(peak,chosen.peak+kv+scratch);assert(peak<=budget,"resident + KV + scratch");
      ledger.push([A,L,plan.bytes,plan.duration,paid?.bytes??0,paid?.ticks??0,name,lease.ticks,lease.stable]);
      a.clear();for(const k of next)a.add(k);
      prior=plan;oldCap=cap;oldKV=kv;history.push(e);if(history.length>8)history.shift();
    }
    assert(A===demand+recovery+kvBytes&&demand+recovery===cold+reloads&&cold===sum([...seen].map(k=>sizes[k])),"byte conservation");
    if(arm==="lru")assert(A===L&&prior.bytes===0,"LRU parity");
    if(arm==="preempt")assert(maxDebt===0,"immediate preemption no debt");
    return {external:A,reference:L,demand,recovery,kvBytes,cold,reloads,discards,peak,forced,
      reservedTicks,usedTicks,maxReserved,maxDebt,finalDebt:prior.bytes,minSlack,leaseRejected,byteRejected,
      unstableRejected,serviceRejected,candidateChecks,admissions,reservations,forecastCount,ledger};
  }
  function tests13(){
    const sizes=[1,2,3];let enumeration=0,feasible=0,copyPlans=0,revoked=0;
    // Independent serial tick reference by repeated service quanta; cross every subset pair.
    for(let am=0;am<8;am++)for(let rm=0;rm<8;rm++)for(let cap=0;cap<=6;cap++){
      const a=new Set([2,0,1].filter(k=>am&(1<<k))),r=new Set([1,2,0].filter(k=>rm&(1<<k)));
      if(occupied(a,sizes)>cap||occupied(r,sizes)>cap)continue;
      for(const rate of [1,2,4])for(let ticks=0;ticks<=8;ticks++)for(const stable of [false,true]){
        const lease={id:42,rate,ticks,setup:1,stable};
        let byteRef=0,tickRef=0;for(const k of r)if(!a.has(k)){
          byteRef+=sizes[k];tickRef++;for(let remaining=sizes[k];remaining>0;remaining-=rate)tickRef++;
        }
        const valid=(byteRef===0||stable)&&tickRef<=ticks,plan=reserve(a,r,sizes,cap,lease);
        assert(plan.ok===valid&&plan.bytes===byteRef&&plan.duration===tickRef,"independent lease reference");
        enumeration++;
        if(valid){
          const copy=new Set(a),out=execute(plan,copy,sizes,cap,lease);
          assert(out.bytes===byteRef&&out.ticks===tickRef&&out.peak<=cap&&JSON.stringify([...copy])===JSON.stringify([...r]),"recovery correctness");
          feasible++;copyPlans+=Number(byteRef>0);
          if(byteRef>0){
            const before=JSON.stringify([...a]),q=new Set(a);let rejected=false;
            try{execute(plan,q,sizes,cap,{...lease,stable:false})}catch(err){rejected=String(err).includes("revoked")}
            assert(rejected&&JSON.stringify([...q])===before,"revocation no mutation");revoked++;
          }
        }
      }
    }
    // Actual CPU byte-copy fixture: distinct backing arrays, direct copy to final destination.
    const amounts=[4096,8192,16384,32768],backing=amounts.map((n,k)=>Uint8Array.from({length:n},(_,i)=>(k*31+i*13)%251));
    const active=new Set([0,2]),target=new Set([1,0,3]),cap=45056;
    const buffers=new Map([...active].map(k=>[k,backing[k].slice()]));
    let copied=0,copyCalls=0,backendPeak=sum([...buffers.values()].map(x=>x.byteLength));
    const backend={
      preflight(p){assert(p.copy.every(k=>backing[k].byteLength===amounts[k]),"backing shape")},
      drop(k){assert(buffers.delete(k),"CPU drop")},
      copy(k){
        const out=new Uint8Array(amounts[k]);out.set(backing[k]);buffers.set(k,out);
        assert(out.buffer!==backing[k].buffer&&out.every((v,i)=>v===backing[k][i]),"CPU payload parity");
        copied+=out.byteLength;copyCalls++;backendPeak=Math.max(backendPeak,sum([...buffers.values()].map(x=>x.byteLength)));
      }
    };
    const lease={id:19,rate:8192,ticks:8,setup:1,stable:true};
    const p=reserve(active,target,amounts,cap,lease);
    assert(p.ok&&p.bytes===40960&&p.duration===7,"CPU fixture plan");
    let rejected=false;try{execute(p,active,amounts,cap,{...lease,ticks:6},backend)}catch(err){rejected=String(err).includes("revoked")}
    assert(rejected&&copied===0&&buffers.size===2&&active.has(2),"CPU preflight revocation");
    const restored=execute(p,active,amounts,cap,lease,backend);
    assert(restored.bytes===copied&&copyCalls===2&&backendPeak===cap&&buffers.size===3&&
      [...buffers].every(([k,v])=>v.every((b,i)=>b===backing[k][i])),"CPU bytes and capacity");
    // Inject a rejection after a reachable positive-debt boundary using a real-scale logical trace.
    let injected=null;
    outer:for(const regime of REGIMES){
      const events=workload(regime,SEEDS[0]),cal=mergeCounts(CAL.flatMap(s=>workload(regime,s)));
      for(const b of BUDGETS){
        const r=replay13(events,geo.sizes,b*MIB,"loose",cal,"resident");
        for(let t=0;t<events.length-1;t++)if(r.ledger[t][2]>0){
          const short=events.slice(0,t+2),q=replay13(short,geo.sizes,b*MIB,"loose",cal,"resident",SCRATCH,t+1);
          assert(q.ledger[t+1][4]===r.ledger[t][2]&&q.ledger[t+1][5]===r.ledger[t][3]&&q.ledger[t+1][6]==="sync_lru","injected reserved fallback");
          injected={regime,budgetMiB:b,step:t+1,bytes:q.ledger[t+1][4],ticks:q.ledger[t+1][5],slack:q.minSlack};break outer;
        }
      }
    }
    assert(injected!==null,"reachable positive-debt fixture");
    return {enumeration,feasible,copyPlans,revoked,cpu:{copied,copyCalls,backendPeak,reservedTicks:p.duration,
      consumedTicks:restored.ticks,revocationRejected:rejected},injected};
  }
  function run13(){
    const checks=tests13(),rows=[];
    for(const regime of REGIMES){
      const cal=mergeCounts(CAL.flatMap(seed=>workload(regime,seed)));
      for(const seed of SEEDS){
        const events=workload(regime,seed);
        for(const budgetMiB of BUDGETS)for(const mode of ["resident","stream"]){
          const out={};for(const arm of ARMS){
            const {ledger,...r}=replay13(events,geo.sizes,budgetMiB*MIB,arm,cal,mode);
            assert(ledger.every(([A,L,D,ticks,,, ,available,stable])=>A+D<=L&&ticks<=available&&(stable||D===0)),"independent all-boundary audit");
            out[arm]=r;
          }
          assert(Object.values(out).every(r=>r.reference===out.lru.external),"common reference");
          rows.push({regime,seed,budgetMiB,mode,steps:events.length,peakKV:Math.max(...events.map(e=>e.live)),out});
        }
      }
    }
    function summary(arm,subset){
      const ds=subset.map(r=>1-r.out[arm].external/r.out.lru.external),rs=subset.map(r=>r.out[arm]);
      const add=k=>sum(rs.map(r=>r[k]));
      return {mean:sum(ds)/ds.length,settledMean:sum(subset.map(r=>1-(r.out[arm].external+r.out[arm].finalDebt)/r.out.lru.external))/subset.length,
        win:ds.filter(x=>x>0).length,tie:ds.filter(x=>x===0).length,loss:ds.filter(x=>x<0).length,worst:Math.min(...ds),
        recovery:add("recovery"),forced:add("forced"),leaseRejected:add("leaseRejected"),byteRejected:add("byteRejected"),
        unstableRejected:add("unstableRejected"),serviceRejected:add("serviceRejected"),
        reservedTicks:add("reservedTicks"),usedTicks:add("usedTicks"),maxReserved:Math.max(...rs.map(r=>r.maxReserved)),
        maxDebt:Math.max(...rs.map(r=>r.maxDebt)),reservations:add("reservations"),checks:add("candidateChecks"),forecastCount:add("forecastCount")};
    }
    const summaries=Object.fromEntries(ARMS.map(a=>[a,summary(a,rows)]));
    const byRegime=REGIMES.flatMap(regime=>["resident","stream"].map(mode=>({regime,mode,...summary("intermittent",rows.filter(r=>r.regime===regime&&r.mode===mode))})));
    assert(rows.length===120,"grid");
    return {schema:"CIM-13-v1",checks,cells:rows.length,policyReplays:rows.length*ARMS.length,
      predictionSteps:sum(rows.map(r=>r.steps))*ARMS.length,summaries,byRegime,rows};
  }
  return run13();
}
console.log(JSON.stringify(cim13()));
