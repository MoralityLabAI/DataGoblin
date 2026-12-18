// BASAL-06: sequential syndrome repair with pinned reusable primitives.
import {readFileSync} from "node:fs";
export function basal06(record){
  const H=8,P=41,lr=.003,seeds=[20261217,20261218,20261219],checkpoints=[0,16,64,256,1024];
  const arms=["frozen_terminal","frozen_trace","init_terminal","init_trace","scratch_terminal","scratch_trace","scratch_sparse"];
  const assert=(ok,m)=>{if(!ok)throw Error(m)};
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const vec=n=>new Float64Array(n),sgn=x=>x>=0?1:-1,coin=r=>r()<.5?-1:1;
  function verifiedLane(h,x,op){const trace=x.map((_,i)=>h*(x.slice(0,i+1).filter((v,j)=>v===-1&&op[j]===1).length%2?-1:1));return {h,x,op,trace,y:trace.at(-1)}}
  function root(width,n,highParity,r){
    const hs=Array.from({length:width},()=>coin(r));hs[width-1]=highParity*hs.slice(0,-1).reduce((a,b)=>a*b,1);
    const lanes=hs.map(h=>{
      const y=coin(r),x=Array.from({length:n},()=>coin(r)),op=Array.from({length:n},()=>coin(r));
      op[0]=op[n-1]=1;
      let prev=h;for(let i=0;i<n-1;i++)if(op[i]===1)prev*=x[i];
      x[n-1]=prev*y;
      const lane=verifiedLane(h,x,op);assert(lane.y===y,"target verifier");return lane;
    });
    const key=JSON.stringify(lanes.map(({h,x,op})=>[h,x,op]));return {id:key,width,n,lanes};
  }
  function pool(num,seed,shape,parity){const r=rng(seed),seen=new Set(),out=[];while(out.length<num){const [w,n]=shape(r),t=root(w,n,parity,r);if(!seen.has(t.id)){seen.add(t.id);out.push(t)}}return out}
  const train=pool(256,60401,r=>[2+Math.floor(r()*3),2+Math.floor(r()*4)],1);
  const suites=Object.fromEntries([[4,5],[8,8],[12,13]].map(([w,n],i)=>[`${w}x${n}`,pool(128,60402+i,()=>[w,n],-1)]));
  const all=[...train,...Object.values(suites).flat()];assert(new Set(all.map(t=>t.id)).size===all.length,"root leakage");
  function cell(w,a,x,op){const z=[a,x,op],h=vec(H);let out=w[40];for(let i=0;i<H;i++){let s=w[24+i];for(let j=0;j<3;j++)s+=w[i*3+j]*z[j];h[i]=Math.tanh(s);out+=w[32+i]*h[i]}return {z,h,a:Math.tanh(out)}}
  function backward(w,c,adj,g){const d=adj*(1-c.a*c.a);g[40]+=d;let da=0;
    for(let i=0;i<H;i++){g[32+i]+=d*c.h[i];const dh=d*w[32+i]*(1-c.h[i]*c.h[i]);g[24+i]+=dh;for(let j=0;j<3;j++)g[i*3+j]+=dh*c.z[j];da+=dh*w[i*3]}return da}
  function objective(w,t,mode,prefix,grad){
    const g=grad?vec(P):null;let loss=0;
    for(let k=0;k<t.width;k++){const l=t.lanes[k],cs=[],adj=vec(t.n);let a=l.h;
      for(let i=0;i<t.n;i++){const c=cell(w,a,l.x[i],l.op[i]);cs.push(c);a=c.a;
        const wt=(mode==="trace"?(i===t.n-1?.5:.5/(t.n-1)):mode==="sparse"?(i===prefix[k]?1:0):(i===t.n-1?1:0))/t.width;
        const d=a-l.trace[i];loss+=wt*d*d;adj[i]=2*wt*d;}
      if(g)for(let i=t.n-1;i>=0;i--){const da=backward(w,cs[i],adj[i],g);if(i)adj[i-1]+=da;}
    }return {loss,g};
  }
  function init(r){const w=Float64Array.from({length:P},()=>.6*(2*r()-1));w.fill(0,24,32);w[40]=0;return w}
  const sourceMap=new Map(record.weights.map(x=>[`${x.seed}:${x.arm}`,x]));
  assert(record.schema==="basal06.source_weights.v1"&&sourceMap.size===6,"source weight record");
  function getSource(seed,mode){const q=sourceMap.get(`${seed-3}:${mode}`);assert(q&&q.weights.length===P&&q.weights.every(Number.isFinite),"source missing");return Float64Array.from(q.weights)}
  function truth(w){let n=0;for(const a of [-1,1])for(const x of [-1,1])for(const op of [-1,1])n+=Number(sgn(cell(w,a,x,op).a)===(op===1?a*x:a));return n}
  for(const seed of seeds)for(const m of ["terminal","trace"])assert(truth(getSource(seed,m))===8,"source truth");
  const gradient={};
  for(const mode of ["terminal","trace","sparse"]){const w=init(rng(60606)),t=train[0],prefix=t.lanes.map((_,i)=>i%t.n),g=objective(w,t,mode,prefix,true).g;let emax=0;
    for(const i of [0,3,14,23,24,31,32,37,40]){const old=w[i],e=1e-5;w[i]=old+e;const a=objective(w,t,mode,prefix,false).loss;w[i]=old-e;const b=objective(w,t,mode,prefix,false).loss;w[i]=old;emax=Math.max(emax,Math.abs(g[i]-(a-b)/(2*e)))}
    assert(emax<1e-7,"gradient "+mode);gradient[mode]=emax;
  }
  function predict(w,t,mode="plain"){
    const answer=[],trace=[];let whole=true,margin=1,cellCalls=0;
    for(let k=0;k<t.width;k++){const l=t.lanes[k];let a=l.h;const path=[];
      const mid=Math.floor(t.n/2);
      for(let i=0;i<t.n;i++){
        let x=l.x[i],op=l.op[i];if(mode==="erased"&&k===0&&i===t.n-1){x=1;op=-1}
        a=cell(w,a,x,op).a;cellCalls++;
        if(i+1===mid){
          if(mode==="reset"&&k===0)a=1;
          if(mode==="replay"&&k===0){a=l.h;for(let j=0;j<mid;j++){a=cell(w,a,l.x[j],l.op[j]).a;cellCalls++}}
          if(mode==="shrink05")a=sgn(a)*.5;
          if(mode==="shrink09")a=sgn(a)*.9;
        }
        const p=sgn(a);path.push(p);whole&&=p===l.trace[i];margin=Math.min(margin,Math.abs(a));
      }
      answer.push(sgn(a));trace.push(path);
    }
    return {answer,trace,whole:Number(whole),margin,cellCalls,exact:Number(answer.every((a,k)=>a===t.lanes[k].y))};
  }
  function variant(t,i){const lanes=t.lanes.map((l,k)=>{if(k!==0)return l;const x=l.x.slice();x[i]*=-1;return verifiedLane(l.h,x,l.op.slice())});assert(lanes[0].y===-t.lanes[0].y,"counterfactual target");return {...t,lanes}}
  const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  function score(w,roots,details=false){
    let exact=0,whole=0,margin=1;const rows=[];
    for(const t of roots){const p=predict(w,t);exact+=p.exact;whole+=p.whole;margin=Math.min(margin,p.margin);if(details)rows.push({id:t.id,exact:p.exact,whole:p.whole,answer:p.answer,margin:p.margin})}
    return {n:roots.length,exact,accuracy:exact/roots.length,whole:whole/roots.length,min_abs:margin,...(details?{rows}:{})};
  }
  function tree(w,t){let calls=0,depth=0;const output=t.lanes.map(l=>{let a=[l.h,...l.x.filter((_,i)=>l.op[i]===1)],d=0;while(a.length>1){const b=[];for(let i=0;i<a.length;i+=2){if(i+1===a.length)b.push(a[i]);else{b.push(sgn(cell(w,a[i],a[i+1],1).a));calls++}}a=b;d++}depth=Math.max(depth,d);return a[0]});return {exact:Number(output.every((p,k)=>p===t.lanes[k].y)),calls,depth}}
  function intervene(w,roots,doTree){
    let erased=0,reset=0,replay=0,shrink05=0,shrink09=0,erasedMismatch=0,resetMismatch=0,replayMismatch=0,treeExact=0,treeCalls=0,serialCalls=0,treeDepth=0,maxSerialDepth=0;
    for(const t of roots){const last=variant(t,t.n-1),first=variant(t,0),a=predict(w,t,"erased"),b=predict(w,last,"erased"),c=predict(w,t,"reset"),d=predict(w,first,"reset"),e=predict(w,t,"replay"),f=predict(w,first,"replay");
      erased+=a.exact+b.exact;reset+=c.exact+d.exact;replay+=e.exact+f.exact;
      erasedMismatch+=Number(!eq(a.answer,b.answer));resetMismatch+=Number(!eq(c.answer,d.answer));replayMismatch+=Number(!eq(e.answer,predict(w,t).answer)||!eq(f.answer,predict(w,first).answer));
      shrink05+=predict(w,t,"shrink05").exact;shrink09+=predict(w,t,"shrink09").exact;
      if(doTree){const q=tree(w,t);treeExact+=q.exact;treeCalls+=q.calls;treeDepth=Math.max(treeDepth,q.depth);serialCalls+=t.width*t.n;maxSerialDepth=Math.max(maxSerialDepth,t.n)}
    }
    const n=roots.length;assert(!erasedMismatch&&!resetMismatch&&!replayMismatch&&erased<=n&&reset<=n,"collision or replay invariant");
    return {n,erased_pair_exact:erased/(2*n),reset_pair_exact:reset/(2*n),replay_pair_exact:replay/(2*n),shrink05:shrink05/n,shrink09:shrink09/n,erasedMismatch,resetMismatch,replayMismatch,...(doTree?{tree:{exact:treeExact/n,calls:treeCalls,depth:treeDepth,serial_calls:serialCalls,serial_depth:maxSerialDepth}}:{})};
  }
  function snapshot(w,details=false){return Object.fromEntries(Object.entries(suites).map(([k,t])=>[k,score(w,t,details)]))}
  const runs=[];
  for(const seed of seeds)for(const arm of arms){
    const frozen=arm.startsWith("frozen"),mode=arm.endsWith("trace")?"trace":arm.endsWith("sparse")?"sparse":"terminal";
    const w=arm.startsWith("scratch")?init(rng(seed^0x243f6a88)):getSource(seed,mode);
    const r=rng(seed^0x9e3779b9),m=vec(P),v=vec(P);let updates=0,labels=0,visits=0,loss=0;
    const curve={0:snapshot(w,frozen)};
    if(!frozen)for(let epoch=0;epoch<4;epoch++){
      loss=0;for(const t of shuffle(train.slice(),r)){
        const prefix=t.lanes.map(()=>Math.floor(r()*t.n));const q=objective(w,t,mode,prefix,true);loss+=q.loss;updates++;labels+=mode==="trace"?t.width*t.n:t.width;visits+=t.width*t.n;
        const c1=1-.9**updates,c2=1-.999**updates;
        for(let i=0;i<P;i++){const d=q.g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=lr*m[i]/c1/(Math.sqrt(v[i]/c2)+1e-8)}
        if(checkpoints.includes(updates))curve[updates]=snapshot(w,updates===1024);
      }
    }
    assert(updates===(frozen?0:1024)&&w.every(Number.isFinite),"training invariant");
    const interventions=Object.fromEntries(Object.entries(suites).map(([k,t])=>[k,intervene(w,t,frozen)]));
    runs.push({seed,arm,updates,labels,cell_visits:visits,last_epoch_loss:frozen?null:loss/train.length,truth:truth(w),curve,interventions,weights:Array.from(w)});
  }
  const summary={};
  for(const arm of arms){const rs=runs.filter(r=>r.arm===arm),avg=f=>rs.reduce((a,r)=>a+f(r),0)/rs.length,steps=arm.startsWith("frozen")?[0]:checkpoints;
    const curves=Object.fromEntries(steps.map(s=>[s,Object.fromEntries(Object.keys(suites).map(k=>[k,{exact:avg(r=>r.curve[s][k].accuracy),whole:avg(r=>r.curve[s][k].whole),min_abs:Math.min(...rs.map(r=>r.curve[s][k].min_abs))}]))]));
    const interventions=Object.fromEntries(Object.keys(suites).map(k=>[k,Object.fromEntries(["erased_pair_exact","reset_pair_exact","replay_pair_exact","shrink05","shrink09"].map(m=>[m,avg(r=>r.interventions[k][m])]))]));
    summary[arm]={updates:rs[0].updates,labels:rs[0].labels,visits:rs[0].cell_visits,truth:rs.map(r=>r.truth),curves,interventions,...(arm.startsWith("frozen")?{tree:Object.fromEntries(Object.keys(suites).map(k=>[k,{exact:avg(r=>r.interventions[k].tree.exact),calls:rs[0].interventions[k].tree.calls,depth:rs[0].interventions[k].tree.depth,serial_calls:rs[0].interventions[k].tree.serial_calls,serial_depth:rs[0].interventions[k].tree.serial_depth}]))}:{})};
  }
  const mean=(arm,s)=>Object.values(summary[arm].curves[s]).reduce((a,r)=>a+r.exact,0)/3;
  const gates={frozen:Object.fromEntries(["frozen_terminal","frozen_trace"].map(a=>[a,Object.values(summary[a].curves[0]).every(x=>x.exact>=.99)])),early:Object.fromEntries(["terminal","trace"].map(m=>{const d=mean("init_"+m,64)-mean("scratch_"+m,64);return [m,{gain:d,pass:d>=.10}]}))};
  // Independent direct parity reference, including paired erasure and reset ceiling witnesses.
  for(const t of all)for(const l of t.lanes)assert(l.y===l.h*(l.x.filter((v,i)=>v===-1&&l.op[i]===1).length%2?-1:1),"direct reference");
  return {schema:"basal06.receipt.v1",scope:"public toy sequential syndrome repair",source:record.source,config:{seeds,checkpoints,train,suites},gradient,summary,gates,runs};
}
const record=JSON.parse(readFileSync(new URL("./basal06_source_weights.json",import.meta.url),"utf8"));
const receipt=basal06(record);
if(process.argv.includes("--check")&&JSON.stringify(receipt)!==JSON.stringify(basal06(record)))throw Error("replay mismatch");
console.log(JSON.stringify(receipt,null,2));
