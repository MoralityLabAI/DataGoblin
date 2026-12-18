// CIM-11 deterministic CPU engineering pilot. Node.js >=18, no dependencies.
function cim11(){
  const MIB=1048576, SEEDS=[11001,11002,11003], CAL=[10901,10902], BUDGETS=[256,512,768,1024,1536];
  const REGIMES=["stationary","alternating","burst","rare_return"];
  const POLICIES=["lru","frozen","current","rolling","sticky","guarded"];
  const CANDIDATES=["frozen","current","rolling","sticky","retain"];
  const assert=(x,m)=>{if(!x)throw Error(m)};
  const sum=(a)=>a.reduce((s,x)=>s+x,0);
  function random(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return Math.floor((x>>>0)/4294967296*n)}}
  function geometry(){
    const d=2048,vocab=49152,head=128,kv=4, sizes=[], sequences=[];
    const mat=n=>Math.ceil(n/2)+2*Math.ceil(n/64);
    for(let bank=0;bank<3;bank++){
      const add=n=>{const id=sizes.length;sizes.push(n);return id};
      const embed=add(mat(d*vocab)),blocks=[];
      for(let b=0;b<14;b++){
        const ff=b>=1&&b<=10?8960:8192;
        blocks.push([add(4*d),add(mat(d*d)),add(mat(d*kv*head)),add(mat(d*kv*head)),
          add(mat(d*d)),add(4*d),add(mat(d*ff)),add(mat(d*ff)),add(mat(d*ff))]);
      }
      const norm=add(4*d),bankSeq={};
      for(const depth of [1,2,4]){
        const word=[0];for(let r=0;r<depth;r++)for(let j=1;j<=10;j++)word.push(j);
        word.push(11,12,13);bankSeq[depth]=[embed,...word.flatMap(j=>blocks[j]),norm,embed];
      }
      assert(sum(sizes.slice(bank*128,(bank+1)*128))===531111936,"geometry bytes");
      sequences.push(bankSeq);
    }
    assert(sizes.length===384,"geometry inventory");
    return {sizes,sequences}
  }
  const geo=geometry();
  function compile(req,live=0,read=0,write=0,extra={}){
    const counts=new Map();for(const k of req)counts.set(k,(counts.get(k)||0)+1);
    return {req,counts,live,read,write,...extra}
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
      let left=sum(specs.map(s=>s.steps)),cursor=0;
      const done=specs.map(()=>0);
      while(left){
        const available=specs.map((s,i)=>i).filter(i=>done[i]<specs[i].steps);
        let i;
        if(regime==="burst"){
          i=available[Math.floor(cursor/4)%available.length];
        }else if(regime==="rare_return"){
          const weights=available.map(j=>specs[j].bank===0?1:4);
          let ticket=r(sum(weights));i=available[0];
          for(let k=0;k<available.length;k++){if(ticket<weights[k]){i=available[k];break}ticket-=weights[k]}
        }else i=available[cursor%available.length];
        cursor++;const s=specs[i],t=done[i]++,prefix=s.prompt+t;
        const per=(4+10*s.depth)*2048,write=(t===0?s.prompt:1)*per,read=prefix*per;
        active.set(s.id,read);
        events.push(compile(geo.sequences[s.bank][s.depth],sum([...active.values()]),read,write,
          {session:s.id,bank:s.bank,depth:s.depth,prefix,append:t===0?s.prompt:1}));
        if(done[i]===s.steps)active.delete(s.id);
        left--;
      }
      assert(active.size===0,"session release");
    }
    return events
  }
  function mergeCounts(events){
    const c=new Map();for(const e of events)for(const [k,n] of e.counts)c.set(k,(c.get(k)||0)+n);return c
  }
  function packed(sizes,scores,cap,resident,bonus=0,retain=false){
    const s=new Set();
    if(retain){for(const k of resident){assert(sizes[k]<=cap,"retain capacity");s.add(k);cap-=sizes[k]}}
    const keys=[...scores.keys()].sort((a,b)=>
      (scores.get(b)+bonus*Number(resident.has(b)))-(scores.get(a)+bonus*Number(resident.has(a)))||
      sizes[b]-sizes[a]||a-b);
    for(const k of keys)if(!s.has(k)&&sizes[k]<=cap){s.add(k);cap-=sizes[k]}
    return s
  }
  function trim(resident,sizes,cap){
    let used=sum([...resident].map(k=>sizes[k])),discard=0;
    while(used>cap){const k=resident.values().next().value;resident.delete(k);used-=sizes[k];discard+=sizes[k]}
    return discard
  }
  function move(resident,sizes,cap,req,pins=null){
    let occupied=sum([...resident].map(k=>sizes[k])),discard=0,miss=0,peak=occupied,loads=[];
    if(pins!==null){
      for(const k of resident)if(!pins.has(k)){resident.delete(k);occupied-=sizes[k];discard+=sizes[k]}
    }
    assert(occupied<=cap,"initial occupancy");
    for(const k of req){
      const n=sizes[k];assert(n>0,"invalid tensor");
      if(resident.has(k)){resident.delete(k);resident.add(k);continue}
      miss+=n;loads.push(k);
      if(n>cap||(pins!==null&&!pins.has(k)))continue;
      while(occupied+n>cap){
        const old=resident.values().next().value;resident.delete(old);occupied-=sizes[old];discard+=sizes[old];
      }
      resident.add(k);occupied+=n;peak=Math.max(peak,occupied);
    }
    assert(peak<=cap&&occupied===sum([...resident].map(k=>sizes[k])),"capacity ledger");
    return {miss,discard,peak,loads}
  }
  function staticCost(counts,sizes,pins,resident){
    let total=0;for(const [k,n] of counts)total+=sizes[k]*(pins.has(k)?Number(!resident.has(k)):n);return total
  }
  function select(sizes,current,history,cal,cap,resident){
    const recent=history.slice(-8),roll=mergeCounts([current,...recent]);
    const forecast=[current,...history.slice(-4)],fc=mergeCounts(forecast);
    const lr=new Set(resident);let baseline=0,immediate=0;
    for(let i=0;i<forecast.length;i++){
      const m=move(lr,sizes,cap,forecast[i].req);baseline+=m.miss;if(i===0)immediate=m.miss
    }
    let best=null;
    for(let i=0;i<CANDIDATES.length;i++){
      const name=CANDIDATES[i],scores=name==="frozen"?cal:name==="current"?current.counts:roll;
      const pins=packed(sizes,scores,cap,resident,name==="sticky"?2:0,name==="retain");
      const now=staticCost(current.counts,sizes,pins,resident);
      const projected=staticCost(fc,sizes,pins,resident);
      const discard=sum([...resident].filter(k=>!pins.has(k)).map(k=>sizes[k]));
      const hurdle=Math.max(1,Math.ceil(discard/4));
      if(now<=immediate&&baseline-projected>=hurdle){
        if(best===null||projected<best.projected||(projected===best.projected&&discard<best.discard)){
          best={name,pins,now,projected,discard,hurdle}
        }
      }
    }
    return {name:best?.name||"lru",pins:best?.pins??null,now:best?.now??immediate,
      baseline,immediate,forecastSteps:forecast.length,projected:best?.projected??baseline,
      hurdle:best?.hurdle??0,evaluations:6}
  }
  function replay(events,sizes,budget,policy,cal,mode,includeLedger=false){
    assert(POLICIES.includes(policy)&&["resident","stream"].includes(mode),"bad arm");
    const resident=new Set(),seen=new Set(),history=[],decisions={},ledger=[];
    let cold=0,reload=0,discard=0,kvRead=0,kvWrite=0,peak=0,evaluations=0,forecastSteps=0,weight=0,switches=0,last=null;
    for(const e of events){
      const kv=mode==="resident"?e.live:0,cap=budget-kv;assert(cap>=0,"infeasible live KV");
      const shrink=trim(resident,sizes,cap);
      let name=policy,pins=null,guard=null;
      if(policy==="guarded"){
        guard=select(sizes,e,history,cal,cap,resident);
        ({name,pins}=guard);evaluations+=guard.evaluations;forecastSteps+=guard.forecastSteps
      }else if(policy!=="lru"){
        const score=policy==="frozen"?cal:policy==="current"?e.counts:mergeCounts([e,...history.slice(-8)]);
        pins=packed(sizes,score,cap,resident,policy==="sticky"?2:0)
      }
      const result=move(resident,sizes,cap,e.req,pins);
      if(guard)assert(result.miss===guard.now&&result.miss<=guard.immediate,"same-state guard parity");
      let a=0,b=0;
      for(const k of result.loads){if(seen.has(k))b+=sizes[k];else{seen.add(k);a+=sizes[k]}}
      assert(a+b===result.miss,"cold/reload conservation");
      const read=mode==="stream"?e.read:0,write=mode==="stream"?e.write:0;
      weight+=result.miss;cold+=a;reload+=b;discard+=shrink+result.discard;kvRead+=read;kvWrite+=write;
      peak=Math.max(peak,result.peak+kv);assert(peak<=budget,"shared pool capacity");
      decisions[name]=(decisions[name]||0)+1;if(last!==null&&name!==last)switches++;last=name;
      if(includeLedger)ledger.push([result.miss,a,b,shrink+result.discard,read,write,result.peak+kv,name,[...resident]]);
      history.push(e);if(history.length>8)history.shift();
    }
    assert(cold===sum([...seen].map(k=>sizes[k]))&&weight===cold+reload,"total ledger");
    return {weight,cold,reload,discard,kvRead,kvWrite,external:weight+kvRead+kvWrite,peak,decisions,switches,
      evaluations,forecastSteps,...(includeLedger?{ledger}:{})}
  }
  function oracle(req,sizes,cap){
    const n=sizes.length,masks=[];for(let m=0;m<1<<n;m++)if(sum(sizes.filter((_,i)=>m&(1<<i)))<=cap)masks.push(m);
    const memo=new Map();function rec(t,m){if(t===req.length)return 0;const key=t+":"+m;if(memo.has(key))return memo.get(key);
      const k=req[t],bit=1<<k,avail=m|bit;let best=Infinity;
      for(const next of masks)if((next&~avail)===0)best=Math.min(best,rec(t+1,next));
      best+=(m&bit)?0:sizes[k];memo.set(key,best);return best}
    return rec(0,0)
  }
  function tests(){
    const sizes=[1,2,3],cal=new Map([[0,2],[1,1],[2,3]]);let exhaustive=0,forecasts=0,hand=0;
    for(let i=0;i<81;i++){
      const seq=Array.from({length:4},(_,j)=>Math.floor(i/3**j)%3);
      const events=seq.map(k=>compile([k]));
      for(let cap=0;cap<=6;cap++){
        const lower=oracle(seq,sizes,cap);
        for(const policy of POLICIES){
          const full=replay(events,sizes,cap,policy,cal,"resident",true);
          assert(full.external>=lower,"offline bound");
          const pre=replay(events.slice(0,2),sizes,cap,policy,cal,"resident",true);
          assert(JSON.stringify(full.ledger.slice(0,2))===JSON.stringify(pre.ledger),"causal prefix");
        }
        // All feasible pinned subsets and feasible starting cache states; forecast vs direct.
        const resident=new Set([0,1].filter(k=>sizes[k]<=cap));trim(resident,sizes,cap);
        for(let m=0;m<8;m++){
          const pins=new Set(sizes.map((_,k)=>k).filter(k=>m&(1<<k)));
          if(sum([...pins].map(k=>sizes[k]))>cap)continue;
          const exact=move(new Set(resident),sizes,cap,seq,pins).miss;
          assert(exact===staticCost(mergeCounts(events),sizes,pins,resident),"static forecast");
          forecasts++;
        }exhaustive++;
      }
    }
    const sizes2=[2,2],events2=[compile([0,1]),compile([0],2,2,2),compile([0,1])],c2=mergeCounts(events2);
    const r=replay(events2,sizes2,4,"lru",c2,"resident",true);
    assert(r.weight===8&&r.cold===4&&r.reload===4&&r.discard===4,"capacity shrink reload");hand++;
    const s=replay(events2,sizes2,4,"lru",c2,"stream");
    assert(s.weight===4&&s.kvRead===2&&s.kvWrite===2&&s.external===8,"stream KV");hand++;
    for(const regime of REGIMES){
      const a=workload(regime,SEEDS[0]),b=workload(regime,SEEDS[0]);
      assert(JSON.stringify(a.map(e=>e.req))===JSON.stringify(b.map(e=>e.req)),"workload determinism");
      const by=new Map();for(const e of a){const old=by.get(e.session);if(old)assert(e.depth===old.depth&&e.bank===old.bank&&e.prefix===old.prefix+1,"session invariant");by.set(e.session,e)}
      assert(Math.max(...a.map(e=>e.live))<256*MIB,"KV budget roster");hand++;
    }
    return {exhaustive,forecastParity:forecasts,hand}
  }
  function run(){
    const checks=tests(),rows=[];
    for(const regime of REGIMES){
      const cal=mergeCounts(CAL.flatMap(seed=>workload(regime,seed)));
      for(const seed of SEEDS){
        const events=workload(regime,seed),logical=sum(events.map(e=>sum(e.req.map(k=>geo.sizes[k]))));
        for(const cap of BUDGETS)for(const mode of ["resident","stream"]){
          const out={};for(const policy of POLICIES)out[policy]=replay(events,geo.sizes,cap*MIB,policy,cal,mode);
          for(const a of Object.values(out))assert(a.weight<=logical&&a.cold===out.lru.cold,"matched trace and cold loads");
          rows.push({regime,seed,budgetMiB:cap,mode,steps:events.length,peakKV:Math.max(...events.map(e=>e.live)),logical,out});
        }
      }
    }
    const compare=(p,b,subset=rows)=>{
      const ds=subset.map(r=>({row:r,delta:1-r.out[p].external/r.out[b].external}));
      let worst=ds.reduce((a,d)=>a.delta<d.delta?a:d);
      return {win:ds.filter(d=>d.delta>0).length,tie:ds.filter(d=>d.delta===0).length,loss:ds.filter(d=>d.delta<0).length,
        mean:sum(ds.map(d=>d.delta))/ds.length,worst:{delta:worst.delta,regime:worst.row.regime,seed:worst.row.seed,
          mode:worst.row.mode,budgetMiB:worst.row.budgetMiB,candidate:worst.row.out[p].external,baseline:worst.row.out[b].external}}
    };
    const comparisons=Object.fromEntries(POLICIES.slice(1).map(p=>[p,compare(p,"lru")]));
    comparisons.guarded_vs_sticky=compare("guarded","sticky");
    const regimes=REGIMES.flatMap(regime=>["resident","stream"].map(mode=>({regime,mode,
      guarded:compare("guarded","lru",rows.filter(r=>r.regime===regime&&r.mode===mode)),
      versusSticky:compare("guarded","sticky",rows.filter(r=>r.regime===regime&&r.mode===mode))})));
    const decisions={};for(const r of rows)for(const [k,n] of Object.entries(r.out.guarded.decisions))decisions[k]=(decisions[k]||0)+n;
    assert(rows.length===120,"grid");
    return {schema:"CIM-11-v1",checks,cells:rows.length,policyReplays:rows.length*POLICIES.length,
      predictionSteps:sum(rows.map(r=>r.steps))*POLICIES.length,guardForecastEvaluations:sum(rows.map(r=>r.out.guarded.evaluations)),
      guardForecastSteps:sum(rows.map(r=>r.out.guarded.forecastSteps)),decisions,comparisons,regimes,rows}
  }
  return run()
}
console.log(JSON.stringify(cim11()));
