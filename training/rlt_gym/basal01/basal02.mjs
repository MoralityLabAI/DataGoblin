// BASAL-02: actual CPU BPTT and Adam optimization of a toy tied RNN.
export function basal02(options={}) {
  const N=8,H=16,T=6,at=2,dose=2.5,epochs=options.epochs??18;
  const seeds=options.seeds??[20261204,20261205,20261206];
  const assert=(v,m)=>{if(!v)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const vec=n=>new Float64Array(n);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const norm=a=>Math.sqrt(dot(a,a));
  const unit=a=>{let n=norm(a);assert(n>1e-10,"zero direction");return a.map(x=>x/n)};
  const direction=r=>unit(Float64Array.from({length:H},()=>r()*2-1));
  const label=id=>Float64Array.from({length:N},(_,i)=>(id>>i)&1?1:-1);
  const input=(y,r)=>y.map(x=>x+(r()*2-1)*.2);
  const offsets={enc:0,rec:H*N,out:H*N+H*H,eb:H*N+H*H+N*H,rb:H*N+H*H+N*H+H,ob:H*N+H*H+N*H+2*H};
  const P=offsets.ob+N;
  function initialize(r){
    const w=Float64Array.from({length:P},()=> (r()*2-1)*.22);
    for(let i=0;i<H;i++)w[offsets.rec+i*H+i]+=.85;
    for(let i=offsets.eb;i<P;i++)w[i]=0;
    return w;
  }
  function encode(w,x){
    const a=vec(H);for(let i=0;i<H;i++){let s=w[offsets.eb+i];for(let j=0;j<N;j++)s+=w[i*N+j]*x[j];a[i]=Math.tanh(s)}return a;
  }
  function step(w,h){
    const a=vec(H);for(let i=0;i<H;i++){let s=w[offsets.rb+i];for(let j=0;j<H;j++)s+=w[offsets.rec+i*H+j]*h[j];a[i]=Math.tanh(s)}return a;
  }
  function read(w,h){
    const a=vec(N);for(let i=0;i<N;i++){let s=w[offsets.ob+i];for(let j=0;j<H;j++)s+=w[offsets.out+i*H+j]*h[j];a[i]=s}return a;
  }
  function forward(w,x,delta){
    const raw=[encode(w,x)],states=[raw[0]];
    for(let t=1;t<=T;t++){
      raw[t]=step(w,states[t-1]);states[t]=t===at&&delta?raw[t].map((v,j)=>v+delta[j]):raw[t];
    }
    return {raw,states};
  }
  function objective(w,x,y,delta,intermediate,gradient){
    const {raw,states}=forward(w,x,delta);const dh=Array.from({length:T+1},()=>vec(H));
    const g=gradient?vec(P):null;let loss=0;
    for(let t=1;t<=T;t++){
      const weight=intermediate?(t===T?.5:.5/(T-1)):(t===T?1:0);
      if(weight===0)continue;
      const z=read(w,states[t]);
      for(let i=0;i<N;i++){
        const m=y[i]*z[i];loss+=weight/N*(Math.max(0,-m)+Math.log1p(Math.exp(-Math.abs(m))));
        if(!g)continue;
        const d=-weight/N*y[i]/(1+Math.exp(m));
        g[offsets.ob+i]+=d;
        for(let j=0;j<H;j++){
          g[offsets.out+i*H+j]+=d*states[t][j];
          dh[t][j]+=d*w[offsets.out+i*H+j];
        }
      }
    }
    if(g){
      for(let t=T;t>=1;t--)for(let i=0;i<H;i++){
        const d=dh[t][i]*(1-raw[t][i]*raw[t][i]);g[offsets.rb+i]+=d;
        for(let j=0;j<H;j++){
          g[offsets.rec+i*H+j]+=d*states[t-1][j];
          dh[t-1][j]+=d*w[offsets.rec+i*H+j];
        }
      }
      for(let i=0;i<H;i++){
        const d=dh[0][i]*(1-raw[0][i]*raw[0][i]);g[offsets.eb+i]+=d;
        for(let j=0;j<N;j++)g[i*N+j]+=d*x[j];
      }
    }
    return {loss,g};
  }
  function gradientCheck(){
    const r=rng(18),w=initialize(r),y=label(173),x=input(y,r),d=direction(r).map(v=>v*dose);
    let worst=0;
    for(const [delta,intermediate] of [[null,false],[d,true]]){
      const g=objective(w,x,y,delta,intermediate,true).g;
      for(const i of [0,23,127,128,211,383,384,417,511,512,527,528,543,544,551]){
        const orig=w[i],eps=1e-5;w[i]=orig+eps;const hi=objective(w,x,y,delta,intermediate,false).loss;
        w[i]=orig-eps;const lo=objective(w,x,y,delta,intermediate,false).loss;w[i]=orig;
        worst=Math.max(worst,Math.abs(g[i]-(hi-lo)/(2*eps)));
      }
    }
    assert(worst<1e-7,"BPTT gradient check");return worst;
  }
  function train(w,ids,seed,arm){
    const r=rng(seed),m=vec(P),v=vec(P);let n=0,loss=0;
    for(let ep=0;ep<epochs;ep++){
      loss=0;
      for(const id of shuffle(ids.slice(),r)){
        const y=label(id),x=input(y,r),d=direction(r).map(v=>v*dose);
        const g=objective(w,x,y,arm.noise?d:null,arm.intermediate,true);
        loss+=g.loss;n++;
        const c1=1-.9**n,c2=1-.999**n;
        for(let i=0;i<P;i++){
          m[i]=.9*m[i]+.1*g.g[i];v[i]=.999*v[i]+.001*g.g[i]*g.g[i];
          w[i]-=.003*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);
        }
      }
    }
    assert(w.every(Number.isFinite),"nonfinite parameters");return {updates:n,last_epoch_loss:loss/ids.length};
  }
  function nullDirection(w,d){
    const basis=[];
    for(let i=0;i<N;i++){
      let row=w.slice(offsets.out+i*H,offsets.out+(i+1)*H);
      for(const b of basis){const p=dot(row,b);row=row.map((v,j)=>v-p*b[j])}
      if(norm(row)>1e-10)basis.push(unit(row));
    }
    let v=d.slice();for(const b of basis){const p=dot(v,b);v=v.map((x,j)=>x-p*b[j])}
    return unit(v);
  }
  function evaluate(w,ids,seed){
    const r=rng(seed),visits=[0,1,2,4,8],kinds=["clean","target","random","null"];
    const stats=Object.fromEntries(kinds.map(k=>[k,visits.map(t=>({t,bit:0,exact:0,selected:0,recovered:0}))]));
    let cases=0,maxProtected=0,maxNormError=0,initialDamage=0;
    for(const id of ids){
      const y=label(id),x=input(y,r),random=direction(r),sel=Math.floor(r()*N);
      let h=encode(w,x);for(let t=1;t<=at;t++)h=step(w,h);
      const z=read(w,h),sgn=z[sel]>=0?1:-1;
      const row=w.slice(offsets.out+sel*H,offsets.out+(sel+1)*H);
      const target=unit(row).map(v=>-sgn*v*dose),rnd=random.map(v=>v*dose);
      const nul=nullDirection(w,random).map(v=>v*dose);
      const deltas={clean:vec(H),target,random:rnd,null:nul};
      const states=Object.fromEntries(kinds.map(k=>[k,h.map((v,j)=>v+deltas[k][j])]));
      for(const k of kinds.slice(1))maxNormError=Math.max(maxNormError,Math.abs(norm(deltas[k])-dose));
      maxProtected=Math.max(maxProtected,...read(w,states.null).map((v,j)=>Math.abs(v-z[j])));
      const right=(v,j)=>Number((v>=0?1:-1)===y[j]);
      const damaged=right(z[sel],sel)&&!right(read(w,states.target)[sel],sel);
      initialDamage+=Number(damaged);cases++;
      for(let t=0;t<=8;t++){
        const ix=visits.indexOf(t);
        if(ix>=0)for(const k of kinds){
          const logits=read(w,states[k]),correct=logits.map(right),s=stats[k][ix];
          s.bit+=correct.reduce((a,b)=>a+b,0);s.exact+=Number(correct.every(Boolean));
          s.selected+=correct[sel];s.recovered+=Number(damaged&&correct[sel]);
        }
        if(t<8)for(const k of kinds)states[k]=step(w,states[k]);
      }
    }
    assert(maxProtected<1e-9 && maxNormError<1e-9,"intervention match");
    return {roots:cases,initial_target_damage:initialDamage,max_null_readout_change:maxProtected,max_dose_error:maxNormError,
      curves:Object.fromEntries(kinds.map(k=>[k,stats[k].map(s=>({visits_after_patch:s.t,bit_accuracy:s.bit/(cases*N),
        exact_accuracy:s.exact/cases,selected_accuracy:s.selected/cases,recovery_on_target_damaged:initialDamage?s.recovered/initialDamage:null}))]))};
  }
  const arms=[{id:"A",noise:false,intermediate:false},{id:"B",noise:false,intermediate:true},
    {id:"C",noise:true,intermediate:false},{id:"D",noise:true,intermediate:true}];
  const grad=gradientCheck(),runs=[];
  for(const seed of seeds){
    const ids=shuffle(Array.from({length:256},(_,i)=>i),rng(seed));
    const tr=ids.slice(0,160),dev=ids.slice(160,192),test=ids.slice(192);
    assert(new Set([...tr,...dev,...test]).size===256,"split overlap");
    const initial=initialize(rng(seed^0x243f6a88));
    for(const arm of arms){
      const w=initial.slice(),training=train(w,tr,seed^0x9e3779b9,arm);
      const evaluation=evaluate(w,test,seed^0xb7e15162);
      runs.push({seed,arm:arm.id,training,split:{train:tr,dev,test},evaluation});
    }
  }
  const summary={};
  for(const arm of arms){
    const rs=runs.filter(r=>r.arm===arm.id),avg=f=>rs.reduce((s,r)=>s+f(r),0)/rs.length;
    summary[arm.id]={updates_per_seed:rs[0].training.updates,
      initial_damage:avg(r=>r.evaluation.initial_target_damage/r.evaluation.roots),
      clean_exact_at_trained_depth:avg(r=>r.evaluation.curves.clean[3].exact_accuracy),
      target_exact_at_trained_depth:avg(r=>r.evaluation.curves.target[3].exact_accuracy),
      curves:Object.fromEntries(["clean","target","random","null"].map(k=>[k,[0,1,2,4,8].map((t,i)=>({
        visits_after_patch:t,bit_accuracy:avg(r=>r.evaluation.curves[k][i].bit_accuracy),
        exact_accuracy:avg(r=>r.evaluation.curves[k][i].exact_accuracy),
        selected_accuracy:avg(r=>r.evaluation.curves[k][i].selected_accuracy),
        recovery_on_target_damaged:(()=>{const n=rs.reduce((s,r)=>s+r.evaluation.initial_target_damage,0);return n?rs.reduce((s,r)=>s+(r.evaluation.curves[k][i].recovery_on_target_damaged??0)*r.evaluation.initial_target_damage,0)/n:null})()}))]))};
  }
  return {schema:"basal02.receipt.v1",scope:"trained toy tied tanh RNN, public development; no native transformer",config:{N,H,T,at,dose,epochs,seeds,arms},parameter_count:P,gradient_max_abs_error:grad,summary,runs};
}

const receipt=basal02();
if(process.argv.includes("--check")&&JSON.stringify(receipt)!==JSON.stringify(basal02()))throw Error("replay mismatch");
console.log(JSON.stringify(receipt,null,2));
