// BASAL-07: heterogeneous primitive routing; public CPU development.
import {readFileSync} from "node:fs";
export function basal07(record){
  const K=6,H=8,D=11,epochs=8,lr=.003,seeds=[20261220,20261221,20261222],checkpoints=[0,64,256,1024,3072];
  const arms=["unified_terminal","unified_trace","unified_sparse","router_terminal","router_trace","router_sparse","router_labels"];
  const names=["xor","and","or","copy","not","carry"],excluded=new Set(["0,5","4,1","3,0","2,4"]);
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const vec=n=>new Float64Array(n),sgn=x=>x>=0?1:-1,coin=r=>r()<.5?-1:1;
  function bitOp(op,a,x,b){const A=Number(a<0),X=Number(x<0),B=Number(b<0);let y;
    switch(op){case 0:y=A^X;break;case 1:y=A&X;break;case 2:y=A|X;break;case 3:y=X;break;case 4:y=1-A;break;case 5:y=Number(A+X+B>=2);break;default:throw Error("op")}
    return 1-2*y;
  }
  const descriptors=names.map((_,o)=>[-1,1].flatMap(a=>[-1,1].flatMap(x=>[-1,1].map(b=>bitOp(o,a,x,b)))));
  assert(new Set(descriptors.map(d=>d.join(","))).size===K,"descriptor collision");
  const hasExcluded=ops=>ops.some((o,i)=>i>0&&excluded.has(`${ops[i-1]},${o}`));
  function root(r,n,held){
    let ops;
    do{ops=Array.from({length:n},()=>Math.floor(r()*K))}while(hasExcluded(ops)!==held);
    const a0=coin(r),polarity=coin(r),aliasToOp=shuffle(Array.from({length:K},(_,i)=>i),r),opToAlias=Array(K);
    aliasToOp.forEach((o,i)=>opToAlias[o]=i);
    const codebook=aliasToOp.map(o=>descriptors[o].slice()),raw=ops.map(o=>({alias:opToAlias[o],x:coin(r)*polarity,b:coin(r)*polarity}));
    const encodedStart=a0*polarity;
    const start=encodedStart*polarity,steps=raw.map((v,i)=>({x:v.x*polarity,b:v.b*polarity,descriptor:codebook[v.alias],op:ops[i]}));
    let a=start;const trace=[];
    for(const s of steps){assert(s.descriptor.join(",")===descriptors[s.op].join(","),"codebook");a=bitOp(s.op,a,s.x,s.b);trace.push(a)}
    const key=JSON.stringify([start,...steps.map(s=>[s.op,s.x,s.b])]);
    return {id:key,start,steps,trace,answer:a,raw:{polarity,encodedStart,codebook,steps:raw}};
  }
  const seen=new Set();
  function pool(num,seed,nf,held){const r=rng(seed),out=[];while(out.length<num){const t=root(r,nf(r),held);if(!seen.has(t.id)){seen.add(t.id);out.push(t)}}return out}
  const train=pool(384,70701,r=>3+Math.floor(r()*4),false);
  const suites={allowed6:pool(128,70702,()=>6,false),excluded6:pool(128,70703,()=>6,true),excluded13:pool(128,70704,()=>13,true),allowed13:pool(128,70705,()=>13,false)};
  const covered=new Set();for(const t of train)t.steps.forEach((s,i)=>covered.add(`${s.op},${i?t.trace[i-1]:t.start},${s.x},${s.b}`));
  assert(covered.size===48&&seen.size===896,"coverage/disjointness");
  const isRouter=a=>a.startsWith("router"),mode=a=>a.split("_")[1],params=a=>isRouter(a)?54:105;
  function init(a,r){const w=Float64Array.from({length:params(a)},()=>.6*(2*r()-1));if(isRouter(a))w.fill(0,48);else{w.fill(0,88,96);w[104]=0}return w}
  const source=new Map(record.weights.filter(x=>x.arm==="terminal").map(x=>[x.seed,x.weights]));
  assert(record.schema==="basal06.source_weights.v1"&&source.size===3,"source");
  function xor(w,a,x){let out=w[40],deriv=0;for(let i=0;i<8;i++){const h=Math.tanh(w[i*3]*a+w[i*3+1]*x+w[i*3+2]+w[24+i]);out+=w[32+i]*h;deriv+=w[32+i]*(1-h*h)*w[i*3]}const v=Math.tanh(out);return [v,deriv*(1-v*v)]}
  function primitive(w,o,a,x,b){switch(o){case 0:return xor(w,a,x);case 1:return [(1+a+x-a*x)/2,(1-x)/2];case 2:return [(-1+a+x+a*x)/2,(1+x)/2];case 3:return [x,0];case 4:return [-a,-1];case 5:return [(a+x+b-a*x*b)/2,(1-x*b)/2];default:throw Error("op")}}
  for(const w of source.values()){assert(w.length===41,"weight size");for(let o=0;o<K;o++)for(const a of [-1,1])for(const x of [-1,1])for(const b of [-1,1])assert(sgn(primitive(w,o,a,x,b)[0])===bitOp(o,a,x,b),"library truth")}
  function unified(w,a,s){const z=[a,s.x,s.b,...s.descriptor],h=vec(H);let y=w[104];for(let i=0;i<H;i++){let v=w[88+i];for(let j=0;j<D;j++)v+=w[i*D+j]*z[j];h[i]=Math.tanh(v);y+=w[96+i]*h[i]}return {z,h,a:Math.tanh(y)}}
  function uniBack(w,c,adj,g){const d=adj*(1-c.a*c.a);g[104]+=d;let da=0;for(let i=0;i<H;i++){g[96+i]+=d*c.h[i];const dh=d*w[96+i]*(1-c.h[i]*c.h[i]);g[88+i]+=dh;for(let j=0;j<D;j++)g[i*D+j]+=dh*c.z[j];da+=dh*w[i*D]}return da}
  function probs(w,d){const p=vec(K);let max=-Infinity;for(let i=0;i<K;i++){let v=w[48+i];for(let j=0;j<8;j++)v+=w[i*8+j]*d[j];p[i]=v;max=Math.max(max,v)}let sum=0;for(let i=0;i<K;i++){p[i]=Math.exp(p[i]-max);sum+=p[i]}for(let i=0;i<K;i++)p[i]/=sum;return p}
  function argmax(p){let k=0;for(let i=1;i<p.length;i++)if(p[i]>p[k])k=i;return k}
  function route(w,lib,a,s){const p=probs(w,s.descriptor),v=vec(K),dv=vec(K);let y=0,dy=0;for(let i=0;i<K;i++){[v[i],dv[i]]=primitive(lib,i,a,s.x,s.b);y+=p[i]*v[i];dy+=p[i]*dv[i]}return {p,v,a:y,dy,d:s.descriptor}}
  function routerBack(c,adj,g){for(let i=0;i<K;i++){const q=adj*c.p[i]*(c.v[i]-c.a);g[48+i]+=q;for(let j=0;j<8;j++)g[i*8+j]+=q*c.d[j]}return adj*c.dy}
  function objective(arm,w,lib,t,prefix,grad){
    const g=grad?vec(w.length):null,n=t.steps.length,m=mode(arm);let loss=0;
    if(m==="labels"){for(const s of t.steps){const p=probs(w,s.descriptor);loss-=Math.log(Math.max(p[s.op],1e-300))/n;if(g)for(let i=0;i<K;i++){const q=(p[i]-Number(i===s.op))/n;g[48+i]+=q;for(let j=0;j<8;j++)g[i*8+j]+=q*s.descriptor[j]}}return {loss,g}}
    const cs=[],adj=vec(n);let a=t.start;
    for(let i=0;i<n;i++){const s=t.steps[i],c=isRouter(arm)?route(w,lib,a,s):unified(w,a,s);cs.push(c);a=c.a;
      const wt=m==="trace"?(i===n-1?.5:.5/(n-1)):m==="sparse"?Number(i===prefix):Number(i===n-1),d=a-t.trace[i];loss+=wt*d*d;adj[i]=2*wt*d}
    if(g)for(let i=n-1;i>=0;i--){const da=isRouter(arm)?routerBack(cs[i],adj[i],g):uniBack(w,cs[i],adj[i],g);if(i)adj[i-1]+=da}
    return {loss,g}
  }
  const gradients={};for(const arm of arms){const w=init(arm,rng(7100)),lib=source.get(20261214),t=train[0],g=objective(arm,w,lib,t,1,true).g;let worst=0;for(const i of [0,3,11,Math.floor(w.length/2),w.length-2,w.length-1]){const old=w[i],e=1e-5;w[i]=old+e;const a=objective(arm,w,lib,t,1,false).loss;w[i]=old-e;const b=objective(arm,w,lib,t,1,false).loss;w[i]=old;worst=Math.max(worst,Math.abs(g[i]-(a-b)/(2*e)))}assert(worst<1e-7,"gradient "+arm);gradients[arm]=worst}
  function predict(arm,w,lib,t,style="hard",patch=null){
    let a=t.start,correct=0;const path=[],routes=[];
    for(let i=0;i<t.steps.length;i++){const s=t.steps[i];if(isRouter(arm)){
        const chosen=style==="oracle"?s.op:patch&&patch.i===i?patch.op:argmax(probs(w,s.descriptor));routes.push(chosen);correct+=Number(chosen===s.op);a=style==="soft"?route(w,lib,a,s).a:primitive(lib,chosen,a,s.x,s.b)[0];
      }else a=unified(w,a,s).a;
      path.push(sgn(a));}
    return {path,routes,route_correct:correct,exact:Number(sgn(a)===t.answer),whole:Number(path.every((v,i)=>v===t.trace[i]))}
  }
  function score(arm,w,lib,roots,details=false){
    let exact=0,whole=0,routes=0,nsteps=0,softExact=0,softWhole=0,oracleExact=0,oracleWhole=0;const rows=[];
    for(const t of roots){const p=predict(arm,w,lib,t);exact+=p.exact;whole+=p.whole;nsteps+=t.steps.length;routes+=p.route_correct;
      if(isRouter(arm)){const s=predict(arm,w,lib,t,"soft"),o=predict(arm,w,lib,t,"oracle");softExact+=s.exact;softWhole+=s.whole;oracleExact+=o.exact;oracleWhole+=o.whole}
      if(details)rows.push({id:t.id,exact:p.exact,whole:p.whole,path:p.path,routes:p.routes})}
    const n=roots.length;return {n,exact:exact/n,whole:whole/n,route:isRouter(arm)?routes/nsteps:null,soft_exact:isRouter(arm)?softExact/n:null,soft_whole:isRouter(arm)?softWhole/n:null,oracle_exact:isRouter(arm)?oracleExact/n:null,oracle_whole:isRouter(arm)?oracleWhole/n:null,...(details?{rows}:{})}
  }
  function truth(arm,w,lib){let n=0,r=0;const rows=[];for(let o=0;o<K;o++)for(const a of [-1,1])for(const x of [-1,1])for(const b of [-1,1]){const s={op:o,x,b,descriptor:descriptors[o]},chosen=isRouter(arm)?argmax(probs(w,s.descriptor)):null,v=isRouter(arm)?primitive(lib,chosen,a,x,b)[0]:unified(w,a,s).a,ok=Number(sgn(v)===bitOp(o,a,x,b));n+=ok;r+=Number(chosen===o);rows.push({o,a,x,b,chosen,correct:ok})}return {correct:n,route:isRouter(arm)?r:null,rows}}
  function exactPatch(t,i,o){let a=t.start;const path=[];for(let j=0;j<t.steps.length;j++){const s=t.steps[j];a=bitOp(j===i?o:s.op,a,s.x,s.b);path.push(a)}return path}
  function choosePatch(t){for(let i=0;i<t.steps.length;i++){const s=t.steps[i];let target=null,sham=null;for(let o=0;o<K;o++)if(o!==s.op){const p=exactPatch(t,i,o);if(p[i]!==t.trace[i]&&p.at(-1)!==t.answer&&target===null)target=o;if(p[i]===t.trace[i]&&sham===null)sham=o}if(target!==null&&sham!==null)return {i,target,sham,actual:s.op}}return null}
  const selections=Object.fromEntries(Object.entries(suites).map(([k,v])=>[k,v.map(choosePatch)]));
  function intervention(arm,w,lib,roots,selection){
    if(!isRouter(arm))return null;
    const rows=[];let n=0,clean=0,siteCorrect=0;
    const metrics=Object.fromEntries(["target","sham","actual"].map(k=>[k,{immediate_change:0,endpoint_change:0,exact:0}]));
    for(let j=0;j<roots.length;j++){const t=roots[j],sel=selection[j];if(!sel)continue;n++;const p=predict(arm,w,lib,t);clean+=p.exact;siteCorrect+=Number(p.routes[sel.i]===sel.actual);const row={id:t.id,...sel,clean_exact:p.exact,site_correct:Number(p.routes[sel.i]===sel.actual)};
      for(const k of ["target","sham","actual"]){const q=predict(arm,w,lib,t,"hard",{i:sel.i,op:sel[k]}),im=Number(p.path[sel.i]!==q.path[sel.i]),end=Number(p.path.at(-1)!==q.path.at(-1));metrics[k].immediate_change+=im;metrics[k].endpoint_change+=end;metrics[k].exact+=q.exact;row[k]={immediate_change:im,endpoint_change:end,exact:q.exact}}
      rows.push(row)}
    assert(n>0,"no eligible patch");
    return {n,total:roots.length,clean:clean/n,site_correct:siteCorrect/n,metrics:Object.fromEntries(Object.entries(metrics).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([m,x])=>[m,x/n]))])),rows}
  }
  const runs=[];
  for(const seed of seeds)for(const arm of arms){
    const lib=source.get(seed-6),w=init(arm,rng(seed^0x243f6a88)),r=rng(seed^0x9e3779b9),m=vec(w.length),v=vec(w.length);assert(lib,"source seed");
    const snapshot=(details=false)=>Object.fromEntries(Object.entries(suites).map(([k,t])=>[k,score(arm,w,lib,t,details)]));
    const curve={0:snapshot()};let updates=0,labels=0,visits=0,branch_evals=0,loss=0;
    for(let ep=0;ep<epochs;ep++){loss=0;for(const t of shuffle(train.slice(),r)){const n=t.steps.length,prefix=Math.floor(r()*n),q=objective(arm,w,lib,t,prefix,true);loss+=q.loss;updates++;labels+=["trace","labels"].includes(mode(arm))?n:1;visits+=mode(arm)==="labels"?0:n;branch_evals+=mode(arm)==="labels"?0:isRouter(arm)?K*n:n;
        const c1=1-.9**updates,c2=1-.999**updates;for(let i=0;i<w.length;i++){const d=q.g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=lr*m[i]/c1/(Math.sqrt(v[i]/c2)+1e-8)}
        if(checkpoints.includes(updates))curve[updates]=snapshot(updates===3072);
      }}
    assert(updates===3072&&w.every(Number.isFinite),"training");
    runs.push({seed,arm,updates,labels,visits,branch_evals,last_epoch_loss:loss/train.length,curve,truth:truth(arm,w,lib),intervention:Object.fromEntries(Object.entries(suites).map(([k,t])=>[k,intervention(arm,w,lib,t,selections[k])])),weights:Array.from(w)});
  }
  const summary={};for(const arm of arms){const rr=runs.filter(r=>r.arm===arm),avg=f=>rr.reduce((s,r)=>s+f(r),0)/rr.length,first=rr[0];const curve={};for(const cp of checkpoints){curve[cp]={};for(const k of Object.keys(suites)){curve[cp][k]=Object.fromEntries(["exact","whole","route","soft_exact","soft_whole","oracle_exact","oracle_whole"].map(m=>[m,isRouter(arm)||m==="exact"||m==="whole"?avg(r=>r.curve[cp][k][m]):null]))}}
    const interventions=isRouter(arm)?Object.fromEntries(Object.keys(suites).map(k=>[k,{n:first.intervention[k].n,clean:avg(r=>r.intervention[k].clean),site_correct:avg(r=>r.intervention[k].site_correct),metrics:Object.fromEntries(["target","sham","actual"].map(t=>[t,Object.fromEntries(["immediate_change","endpoint_change","exact"].map(m=>[m,avg(r=>r.intervention[k].metrics[t][m])]))]))}])):null;
    summary[arm]={updates:first.updates,labels:first.labels,visits:first.visits,branch_evals:first.branch_evals,truth:rr.map(r=>r.truth.correct),route_truth:rr.map(r=>r.truth.route),curve,interventions};
  }
  const primary=summary.router_trace.curve[3072],unifiedFinal=summary.unified_trace.curve[3072],ks=["excluded6","excluded13"];
  const gain=ks.reduce((s,k)=>s+primary[k].exact-unifiedFinal[k].exact,0)/ks.length;
  const gates={absolute:ks.every(k=>primary[k].exact>=.95&&primary[k].whole>=.95&&primary[k].route>=.95),gain,gain_gate:gain>=.10};
  return {schema:"basal07.receipt.v1",scope:"public scalar hybrid primitive routing",source:record.source,config:{names,seeds,checkpoints,excluded:[...excluded],train,suites,coverage:[...covered]},gradients,gates,summary,runs};
}
const record=JSON.parse(readFileSync(new URL("./basal06_source_weights.json",import.meta.url),"utf8"));
const receipt=basal07(record);
if(process.argv.includes("--check")&&JSON.stringify(receipt)!==JSON.stringify(basal07(record)))throw Error("replay mismatch");
console.log(JSON.stringify(receipt,null,2));
