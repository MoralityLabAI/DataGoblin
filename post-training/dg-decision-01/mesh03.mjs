// DG-MESH-03: exact finite-menu certificates, deterministic CPU campaign.
// Node 18+; no packages or paid calls.
import { writeFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
export function mesh03(seed=20261129, sizes=[16,32,64,128,256], counts=[12,6,10], targets=12, keepData=false, includeInternals=false, clock=null) {
  const fams=["scheduling","finite_proof_repair","storyworld_resource"];
  const rng=(seed)=>{let s=seed>>>0;return (n)=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)%n;}};
  const range=n=>Array.from({length:n},(_,i)=>i);
  const sum=a=>a.reduce((x,y)=>x+y,0);
  const dot=(a,b)=>sum(a.map((x,i)=>x*b[i]));
  const permutation=(k,r)=>{const p=range(k);for(let i=k-1;i>0;i--){let j=r(i+1);[p[i],p[j]]=[p[j],p[i]];}return p;};
  const masks=[0xaaaa,0xcccc,0xf0f0,0xff00];
  const goal0=(masks[0]&masks[1])|masks[2];
  function makeRoot(f,n,root) {
    const r=rng(root), rows=[], domain=(a,b)=>a+r(b-a+1);
    let base,lo,hi,guard,altGuard=null,dim,scoreUnits;
    const radius=1+r(3);
    const box=base=>[base.map(x=>Math.max(1,x-radius)),base.map(x=>x+radius)];
    if(f==="scheduling"){
      const j=7;
      const seen=new Set();
      while(rows.length<n){
        const p=permutation(j,r), key=p.join(",");
        if(seen.has(key))continue;seen.add(key);
        const v=Array(j*j).fill(0);
        for(let a=0;a<j;a++)for(let b=a+1;b<j;b++)v[p[a]*j+p[b]]=1;
        rows.push({id:rows.length,plan:p,v});
      }
      base=range(2*j).map(()=>domain(4,15));[lo,hi]=box(base);guard=0;dim=j*j;scoreUnits=2*j;
    } else if(f==="finite_proof_repair"){
      // A repair is a Boolean expression built by applying a sequence of rewrites
      // to the public goal. Truth-table equivalence over all 16 valuations is exact.
      for(let i=0;i<n;i++){
        let m=goal0;const ops=[],v=[1,0,0,0];
        for(let k=0;k<2+r(4);k++){
          const op=r(8),x=r(4);ops.push([op,x]);v[0]++;
          if(op===0){m=m&m;v[1]++;}
          else if(op===1){m=m|m;v[1]++;}
          else if(op===2){m=(~(~m))&65535;v[2]++;}
          else if(op===3){m=m|0;v[1]++;}
          else if(op===4){m=m&65535;v[1]++;}
          else if(op===5){m=(m^masks[x])&65535;v[3]++;}
          else if(op===6){m=m&masks[x];v[3]++;}
          else {m=m|masks[x];v[3]++;}
        }
        rows.push({id:i,plan:ops,v,mask:m});
      }
      // Ensure a correct repair for the primary and alternate goals.
      rows[0]={id:0,plan:[[0,0]],v:[2,1,0,0],mask:goal0};
      rows[1]={id:1,plan:[[5,0]],v:[2,0,0,1],mask:goal0^masks[0]};
      base=range(4).map(()=>domain(3,12));[lo,hi]=box(base);guard=goal0;altGuard=rows[1].mask;dim=4;scoreUnits=8;
    } else {
      // State transitions on a fixed plan: inventory, reputation, fatigue.
      // Trade and quest payoffs depend on accumulated state.
      for(let i=0;i<n;i++){
        const plan=range(8).map(()=>r(6));let cash=0,minCash=0,rep=0,fat=0,gold=0,quest=0,harm=0;
        for(const a of plan){
          if(a===0){cash+=2;fat++;}
          if(a===1){cash-=3;rep+=2;}
          if(a===2){cash-=2;gold+=1+Math.max(0,rep);fat+=2;}
          if(a===3){cash+=1;fat=Math.max(0,fat-2);}
          if(a===4){cash-=1;quest+=1+(rep>1?1:0);rep++;}
          if(a===5){cash+=4;harm++;rep=Math.max(0,rep-2);}
          minCash=Math.min(minCash,cash);
        }
        rows.push({id:i,plan,v:[-gold,-quest,-rep,fat,harm,-cash],need:-minCash});
      }
      rows[0]={id:0,plan:Array(8).fill(0),v:[0,0,0,8,0,-16],need:0};
      base=range(6).map(()=>domain(3,12));[lo,hi]=box(base);guard=5+r(6);altGuard=guard+3;dim=6;scoreUnits=12;
    }
    const weights=x=>f==="scheduling"?range(49).map(i=>x[Math.floor(i/7)]*x[7+i%7]):x;
    const feas=(row,ctx)=>f==="scheduling"|| (f==="finite_proof_repair"?row.mask===ctx.guard:row.need<=ctx.guard);
    function value(row,ctx){
      if(f!=="scheduling")return dot(row.v,ctx.x);
      let elapsed=0,cost=0;
      for(const j of row.plan){cost+=elapsed*ctx.x[7+j];elapsed+=ctx.x[j];}
      return cost;
    }
    function solve(ctx,cache=new Map()){
      let best=null,bestValue=Infinity,work=0,calls=0;
      for(const row of rows){
        work++; // feasibility probe (constant-time on precompiled menu)
        if(!feas(row,ctx))continue;
        let v=cache.get(row.id);
        if(v===undefined){v=value(row,ctx);cache.set(row.id,v);calls++;work+=scoreUnits;}
        if(v<bestValue){best=row.id;bestValue=v;}
      }
      if(best===null)throw Error("empty feasible set");
      return {id:best,value:bestValue,work,calls};
    }
    const source=solve({x:base,guard}),p=rows[source.id],residual=[],lower=[];
    const compileStarted=clock?clock():0;
    const wlo=weights(lo),whi=weights(hi);
    let compileWork=0,feasibleCount=0;
    for(const row of rows){
      compileWork++;
      if(!feas(row,{guard})||row.id===p.id)continue;
      feasibleCount++;
      let bound=0;
      for(let k=0;k<dim;k++){
        const d=row.v[k]-p.v[k];bound+=d*(d>=0?wlo[k]:whi[k]);compileWork+=3;
      }
      if(bound<0){residual.push(row.id);lower.push(bound);}
    }
    const order=residual.map((id,i)=>[id,lower[i]]).sort((a,b)=>a[1]-b[1]||a[0]-b[0]).map(x=>x[0]);
    const fraction=residual.length/Math.max(1,feasibleCount);
    const compileMs=clock?clock()-compileStarted:0;
    function context(i){
      let x=base.map((_,k)=>lo[k]+r(hi[k]-lo[k]+1)),g=guard;
      // Keep all draws. Outside-domain and changed-feasibility controls are unfiltered.
      if(i%8===0)x[r(x.length)]+=2*radius+1;
      if(i%7===0&&altGuard!==null)g=altGuard;
      return {x,guard:g};
    }
    function transport(ctx,ordered){
      const guardWork=1+2*ctx.x.length;
      const compatible=ctx.guard===guard&&ctx.x.every((v,k)=>v>=lo[k]&&v<=hi[k]);
      if(!compatible){const s=solve(ctx);return {...s,work:s.work+guardWork,compatible,accepted:false,checked:0};}
      // All omitted challengers have a nonnegative lower score gap over the box.
      if(!residual.length)return {id:p.id,value:null,work:guardWork, calls:0,compatible,accepted:true,checked:0};
      const v=value(p,ctx),memo=new Map([[p.id,v]]);let work=guardWork+scoreUnits,calls=1,checked=0;
      for(const id of ordered?order:residual){
        const vj=value(rows[id],ctx);memo.set(id,vj);work+=scoreUnits+1;calls++;checked++;
        if(vj<v){
          const s=solve(ctx,memo);
          return {id:s.id,value:s.value,work:work+s.work,calls:calls+s.calls,compatible,accepted:false,checked};
        }
      }
      return {id:p.id,value:v,work,calls,compatible,accepted:true,checked};
    }
    return {rows,base,lo,hi,guard,source,compileWork,compileMs,scoreUnits,residual,feasibleCount,fraction,context,solve,transport,value,feas};
  }
  function feature(f,n,frac){return `${f}:${n<=64?"small":"large"}:${Math.min(3,Math.floor(frac*4))}`;}
  const roots={train:[],dev:[],confirm:[]},trainData=[];
  for(let fi=0;fi<fams.length;fi++)for(let ni=0;ni<sizes.length;ni++){
    let offset=0;
    for(let si=0;si<3;si++){
      const split=["train","dev","confirm"][si];
      for(let k=0;k<counts[si];k++){
        const root=(seed+fi*10000000+ni*100000+offset+k+1)>>>0,f=fams[fi],n=sizes[ni],m=makeRoot(f,n,root),cases=[];
        for(let j=0;j<targets;j++){
          const ctx=m.context(j);let direct,ordered,directMs=0,orderedMs=0;
          const getDirect=()=>{const t=clock?clock():0;direct=m.solve(ctx);if(clock)directMs=clock()-t;};
          const getOrdered=()=>{const t=clock?clock():0;ordered=m.transport(ctx,true);if(clock)orderedMs=clock()-t;};
          if((j+k)%2){getOrdered();getDirect();}else{getDirect();getOrdered();}
          const cache=m.transport(ctx,false);
          for(const v of [cache,ordered]){
            if(!m.feas(m.rows[v.id],ctx)||m.value(m.rows[v.id],ctx)!==direct.value)throw Error(`unsound ${root}:${j}`);
          }
          const naiveCorrect=m.feas(m.rows[m.source.id],ctx)&&m.value(m.rows[m.source.id],ctx)===direct.value;
          cases.push({direct,cache,ordered,naiveCorrect,ctx,...(clock?{directMs,orderedMs}:{})});
          if(keepData&&split==="train"&&(keepData==="full"||(n<=32&&k<2&&j<4))){
            const candidates=m.rows.map(x=>({id:x.id,plan:x.plan,v:x.v,...(x.mask===undefined?{}:{mask:x.mask}),...(x.need===undefined?{}:{need:x.need})}));
            trainData.push({schema:"dg-mesh03.train.v1",evidence:"exact_procedural",split,root,family:f,context:ctx,source_context:{x:m.base,guard:m.guard},candidates,source_proposal:m.source.id,remaining_challengers:m.residual,
              target:{action_id:direct.id,min_score:direct.value,certificate_reused:ordered.accepted},cost:{direct:direct.work,verify:ordered.work},verified_correct:true});
          }
        }
        roots[split].push({root,f,n,key:feature(f,n,m.fraction),fraction:m.fraction,compileWork:m.compileWork,...(clock?{compileMs:m.compileMs}:{}),cases});
      }
      offset+=counts[si];
    }
  }
  // Learn mean incremental savings in feature bins from train roots only.
  // Cache compilation is charged once per root, even when the controller skips reuse.
  const stats={};
  for(const m of roots.train){
    const z=stats[m.key]??={gain:0,n:0};
    for(const c of m.cases){z.gain+=(c.direct.work-c.ordered.work-m.compileWork/targets)/Math.max(1,c.direct.work);z.n++;}
  }
  const learned=Object.fromEntries(Object.entries(stats).map(([k,v])=>[k,v.gain/v.n]));
  const thresholds=[-0.25,0,0.05,0.1,0.2,0.4,1.01];
  const use=(m,threshold)=> (learned[m.key]??-1)>threshold;
  function aggregate(ms,threshold){
    const a={roots:ms.length,targets:0,naiveWrong:0,compatible:0,accepted:0,zeroQuery:0,baselineWork:0,baselineCalls:0,cacheWork:0,cacheCalls:0,orderedWork:0,orderedCalls:0,compileWork:0,controllerWork:0,controllerCalls:0,controllerRoots:0,oracleWork:0,residualFraction:0};
    for(const m of ms){
      a.compileWork+=m.compileWork;a.residualFraction+=m.fraction;const chosen=use(m,threshold);
      if(chosen)a.controllerRoots++;
      // Compiling is necessary to observe residual fraction, charged regardless of choice.
      for(const c of m.cases){
        a.targets++;a.naiveWrong+=Number(!c.naiveCorrect);a.compatible+=Number(c.ordered.compatible);a.accepted+=Number(c.ordered.accepted);a.zeroQuery+=Number(c.ordered.accepted&&c.ordered.calls===0);
        a.baselineWork+=c.direct.work;a.baselineCalls+=c.direct.calls;a.cacheWork+=c.cache.work;a.cacheCalls+=c.cache.calls;a.orderedWork+=c.ordered.work;a.orderedCalls+=c.ordered.calls;
        const p=chosen?c.ordered:c.direct;a.controllerWork+=p.work;a.controllerCalls+=p.calls;a.oracleWork+=Math.min(c.direct.work,c.ordered.work);
      }
    }
    a.cacheWorkAmortized=a.cacheWork+a.compileWork;a.orderedWorkAmortized=a.orderedWork+a.compileWork;a.controllerWorkAmortized=a.controllerWork+a.compileWork;a.oracleWorkAmortized=a.oracleWork+a.compileWork;
    a.residualFraction/=Math.max(1,a.roots);
    return a;
  }
  let threshold=thresholds[0],best=Infinity;
  for(const t of thresholds){const v=aggregate(roots.dev,t).controllerWorkAmortized;if(v<best){best=v;threshold=t;}}
  const byCell={};for(const f of fams)for(const n of sizes)byCell[`${f}:${n}`]=aggregate(roots.confirm.filter(m=>m.f===f&&m.n===n),threshold);
  const byFamily={};for(const f of fams)byFamily[f]=aggregate(roots.confirm.filter(m=>m.f===f),threshold);
  const report={schema:"dg-mesh03.scaled.v1",seed,sizes,counts,targetsPerRoot:targets,evidence:"exact procedural CPU operation accounting; no model weights or wall-clock claims",splitRoots:Object.fromEntries(Object.entries(roots).map(([k,v])=>[k,v.map(x=>x.root)])),frozen:{threshold,learned},dev:aggregate(roots.dev,threshold),confirm:aggregate(roots.confirm,threshold),byFamily,byCell,verificationErrors:0};
  return {report,trainData,...(includeInternals?{roots}:{})};
}

if (process.argv[1] && import.meta.url === new URL('file:' + process.argv[1]).href) {
  const out=process.argv[2]; if(!out) throw Error('usage: node mesh03.mjs report.json [train.jsonl]');
  const t=performance.now(); const {report,trainData}=mesh03(20261129,[16,32,64,128,256],[12,6,10],12,process.argv.includes('--full')?'full':!!process.argv[3]);
  writeFileSync(out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  if(process.argv[3])writeFileSync(process.argv[3],trainData.map(x=>JSON.stringify(x)).join('\n')+'\n',{flag:'wx'});
  console.log(JSON.stringify({elapsed_ms:performance.now()-t,summary:report.confirm}));
}
