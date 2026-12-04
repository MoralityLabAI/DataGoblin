// Post-result BASAL-05 diagnostic; derived from primary 359c8c4. Same training schedule. Adds odd lengths and continuous invariant checks.
export function basal05Diagnostic(){
  const seeds=[20261214,20261215,20261216],epochs=12,lr=.003,H=8;
  const arms=["terminal","trace","teacher","product","direct_slots","direct_count"];
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const vec=n=>new Float64Array(n),sign=x=>x>=0?1:-1;
  function task(n,id,allxor=false){
    const x=[],op=[],trace=[];let a=1,neg=0,k=id;
    for(let i=0;i<n;i++){
      const d=k%(allxor?2:4);k=Math.floor(k/(allxor?2:4));
      x.push(d%2?-1:1);op.push(allxor||d>=2?1:-1);
      if(op[i]===1){a*=x[i];neg+=Number(x[i]===-1)}
      trace.push(a);
      const independent=x.slice(0,i+1).filter((v,j)=>v===-1&&op[j]===1).length%2?-1:1;
      assert(a===independent,"trace");
    }
    return {id:`${n}:${allxor?"xor":"mixed"}:${id}`,n,x,op,trace,y:neg%2?-1:1,count:neg};
  }
  function sample(n,num,seed,kind,exclude=new Set()){
    const r=rng(seed),limit=kind==="xor"?2**n:4**n,ids=new Set(),out=[];
    if(kind==="train"){
      const pool=Array.from({length:limit},(_,i)=>i).filter(id=>{const t=task(n,id);return n===2||!t.op.every(v=>v===1)});
      for(const id of shuffle(pool,r).slice(0,num))out.push(task(n,id));
    }else{
      while(out.length<num){
        const id=limit>2**32?Math.floor(r()*(limit/2**32))*2**32+Math.floor(r()*2**32):Math.floor(r()*limit);if(ids.has(id))continue;ids.add(id);const t=task(n,id,kind==="xor");
        if((kind!=="xor"&&new Set(t.op).size!==2)||exclude.has(t.id))continue;out.push(t);
      }
    }
    return out;
  }
  const train=[2,3,4,5,6].flatMap(n=>sample(n,256,48000+n,"train"));
  const keys=new Set(train.map(t=>t.id));assert(keys.size===train.length,"train duplicates");
  const dev=sample(7,256,48007,"mixed");
  const held=Object.fromEntries([8,12,16].map(n=>[n,sample(n,256,48000+n,"mixed")]));
  const allxor=Object.fromEntries([8,12,16].map(n=>[n,sample(n,256,48100+n,"xor")]));
  const short=Object.fromEntries([5,6].map(n=>[n,sample(n,128,48200+n,"mixed",keys)]));
  const coverage=new Set();for(const t of train)for(let i=0;i<t.n;i++)coverage.add(`${i?t.trace[i-1]:1},${t.x[i]},${t.op[i]}`);
  assert(coverage.size===8,"truth coverage");
  const dim=arm=>arm==="product"?6:arm==="direct_slots"?32:arm==="direct_count"?1:3;
  const recur=arm=>!arm.startsWith("direct");
  const params=arm=>H*dim(arm)+2*H+1;
  function init(arm,r){const w=Float64Array.from({length:params(arm)},()=>.6*(2*r()-1));const D=dim(arm);w.fill(0,H*D,H*D+H);w[w.length-1]=0;return w}
  function features(arm,a,x,op){
    if(arm==="product")return [a,x,op,a*x,a*op,a*x*op];
    return [a,x,op];
  }
  function directFeatures(arm,t){
    if(arm==="direct_count")return [t.count/6];
    const a=vec(32);for(let i=0;i<t.n;i++){a[2*i]=t.x[i];a[2*i+1]=t.op[i]}return a;
  }
  function cell(w,z){
    const D=z.length,B=H*D,O=B+H,h=vec(H);let out=w[O+H];
    for(let i=0;i<H;i++){let v=w[B+i];for(let j=0;j<D;j++)v+=w[i*D+j]*z[j];h[i]=Math.tanh(v);out+=w[O+i]*h[i]}
    return {z,h,a:Math.tanh(out)};
  }
  function backward(w,c,adj,g){
    const D=c.z.length,B=H*D,O=B+H,d=adj*(1-c.a*c.a),dz=vec(D);g[O+H]+=d;
    for(let i=0;i<H;i++){
      g[O+i]+=d*c.h[i];const dh=d*w[O+i]*(1-c.h[i]*c.h[i]);g[B+i]+=dh;
      for(let j=0;j<D;j++){g[i*D+j]+=dh*c.z[j];dz[j]+=dh*w[i*D+j]}
    }
    return dz;
  }
  function objective(arm,w,t,grad){
    const g=grad?vec(w.length):null;
    if(!recur(arm)){
      const c=cell(w,directFeatures(arm,t)),d=c.a-t.y;if(g)backward(w,c,2*d,g);return {loss:d*d,g};
    }
    const cs=[],adj=vec(t.n);let a=1,loss=0;
    for(let i=0;i<t.n;i++){
      const prev=arm==="teacher"?(i?t.trace[i-1]:1):a;
      const c=cell(w,features(arm,prev,t.x[i],t.op[i]));cs.push(c);a=c.a;
      const wt=arm==="teacher"?1/t.n:arm==="trace"?(i===t.n-1?.5:.5/(t.n-1)):(i===t.n-1?1:0),d=a-t.trace[i];
      loss+=wt*d*d;adj[i]=2*wt*d;
    }
    if(g)for(let i=t.n-1;i>=0;i--){
      const dz=backward(w,cs[i],adj[i],g);
      if(i&&arm!=="teacher")adj[i-1]+=dz[0]+(arm==="product"?dz[3]*t.x[i]+dz[4]*t.op[i]+dz[5]*t.x[i]*t.op[i]:0);
    }
    return {loss,g};
  }
  const gradient={};for(const arm of arms){const w=init(arm,rng(641)),t=task(4,235),g=objective(arm,w,t,true).g;let err=0;
    for(const i of [...new Set([0,1,dim(arm)-1,Math.floor(w.length/2),w.length-H-2,w.length-2,w.length-1])]){
      const old=w[i],e=1e-5;w[i]=old+e;const hi=objective(arm,w,t,false).loss;w[i]=old-e;const lo=objective(arm,w,t,false).loss;w[i]=old;err=Math.max(err,Math.abs(g[i]-(hi-lo)/(2*e)));
    }
    assert(err<1e-7,"gradient "+arm);gradient[arm]=err;
  }
  function fit(arm,w,seed){const r=rng(seed^0x9e3779b9),m=vec(w.length),v=vec(w.length);let n=0,labels=0,visits=0,loss=0;
    for(let ep=0;ep<epochs;ep++){
      loss=0;for(const t of shuffle(train.slice(),r)){
        const q=objective(arm,w,t,true);loss+=q.loss;n++;labels+=arm==="trace"||arm==="teacher"?t.n:1;visits+=recur(arm)?t.n:1;
        const c1=1-.9**n,c2=1-.999**n;
        for(let i=0;i<w.length;i++){const d=q.g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=lr*m[i]/c1/(Math.sqrt(v[i]/c2)+1e-8)}
      }
    }
    assert(w.every(Number.isFinite),"nonfinite");return {updates:n,labels,cell_visits:visits,last_epoch_loss:loss/train.length};
  }
  function evaluate(arm,w,tasks){
    let exact=0,whole=0,minSum=0,globalMin=1,correctSteps=0,totalSteps=0;const rows=[];
    for(const t of tasks){
      let a=1,traceOK=true,min=1;const pred=[];
      if(recur(arm)){
        for(let i=0;i<t.n;i++){
          a=cell(w,features(arm,a,t.x[i],t.op[i])).a;pred.push(sign(a));
          const ok=sign(a)===t.trace[i];traceOK&&=ok;correctSteps+=Number(ok);totalSteps++;min=Math.min(min,Math.abs(a));
        }
        whole+=Number(traceOK);minSum+=min;globalMin=Math.min(globalMin,min);
      }else a=cell(w,directFeatures(arm,t)).a;
      exact+=Number(sign(a)===t.y);rows.push({id:t.id,exact:Number(sign(a)===t.y),whole:recur(arm)?Number(traceOK):null,min_abs:recur(arm)?min:null,pred:recur(arm)?pred:sign(a)});
    }
    const n=tasks.length;return {n,exact,accuracy:exact/n,whole:recur(arm)?whole/n:null,step_accuracy:recur(arm)?correctSteps/totalSteps:null,mean_min_abs:recur(arm)?minSum/n:null,global_min_abs:recur(arm)?globalMin:null,rows};
  }
  function truth(arm,w){if(!recur(arm))return null;const rows=[];for(const a of [-1,1])for(const x of [-1,1])for(const op of [-1,1]){const value=cell(w,features(arm,a,x,op)).a,y=op===1?a*x:a;rows.push({a,x,op,value,y,correct:Number(sign(value)===y)})}return {correct:rows.reduce((s,x)=>s+x.correct,0),rows}}
  // Post-result tests: odd lengths, plus sufficient scalar invariant-region checks.
  const odd=Object.fromEntries([9,13,17].map(n=>[n,sample(n,256,58300+n,"mixed")]));
  function invariant(arm,w){
    if(!recur(arm))return null;
    const D=dim(arm), B=H*D,O=B+H;
    // |dF/da| <= sum |v_i| (|W_i,0| + product-feature derivative magnitudes).
    const bound=Array.from({length:H},(_,i)=>Math.abs(w[O+i])*(Math.abs(w[i*D])+
      (arm==="product"?Math.abs(w[i*D+3])+Math.abs(w[i*D+4])+Math.abs(w[i*D+5]):0))).reduce((a,b)=>a+b,0);
    const subdivisions=2048, tests=[];
    for(const radius of [.1,.25,.5,.75,.9]){
      let margin=Infinity;
      for(const s of [-1,1])for(const x of [-1,1])for(const op of [-1,1]){
        const y=op===1?s*x:s,step=(1-radius)/subdivisions;
        for(let i=0;i<subdivisions;i++){
          const a=s*(radius+(i+.5)*step);
          const val=y*cell(w,features(arm,a,x,op)).a;
          margin=Math.min(margin,val-bound*step/2-radius);
        }
      }
      tests.push({radius,lower_margin:margin,passes:margin>1e-8});
    }
    return {derivative_bound:bound,subdivisions,tests};
  }
  const runs=[];
  for(const seed of seeds)for(const arm of arms){
    const w=init(arm,rng(seed^0x243f6a88)),training=fit(arm,w,seed),scores={train:evaluate(arm,w,train),dev:evaluate(arm,w,dev),short:Object.fromEntries(Object.entries(short).map(([n,t])=>[n,evaluate(arm,w,t)])),held:Object.fromEntries(Object.entries(held).map(([n,t])=>[n,evaluate(arm,w,t)])),xor:Object.fromEntries(Object.entries(allxor).map(([n,t])=>[n,evaluate(arm,w,t)]))};
    runs.push({seed,arm,training,truth:truth(arm,w),scores,weights:Array.from(w),odd:Object.fromEntries(Object.entries(odd).filter(([n])=>arm!=="direct_slots"||Number(n)<=16).map(([n,t])=>[n,evaluate(arm,w,t)])),invariant:invariant(arm,w)});
  }
  const summary={};for(const arm of arms){const rr=runs.filter(r=>r.arm===arm),avg=f=>rr.reduce((s,r)=>s+f(r),0)/rr.length;summary[arm]={
    parameters:params(arm),labels:rr[0].training.labels,visits:rr[0].training.cell_visits,train:avg(r=>r.scores.train.accuracy),dev:avg(r=>r.scores.dev.accuracy),
    short:Object.fromEntries([5,6].map(n=>[n,avg(r=>r.scores.short[n].accuracy)])),
    held:Object.fromEntries([8,12,16].map(n=>[n,avg(r=>r.scores.held[n].accuracy)])),
    xor:Object.fromEntries([8,12,16].map(n=>[n,avg(r=>r.scores.xor[n].accuracy)])),
    whole:recur(arm)?Object.fromEntries([8,12,16].map(n=>[n,avg(r=>r.scores.held[n].whole)])):null,
    truth:recur(arm)?rr.map(r=>r.truth.correct):null,mean_loss:avg(r=>r.training.last_epoch_loss)
  }}
  const meanLong=a=>Object.values(summary[a].held).reduce((s,x)=>s+x,0)/3;
  const delta=meanLong("trace")-meanLong("terminal"),clean=summary.trace.train-summary.terminal.train,gate={long_delta:delta,train_delta:clean,pass:delta>=.10&&clean>=-.05};
  return {schema:"basal05.receipt.v1",scope:"public compositional parity development",config:{seeds,epochs,lr,H,train_counts:Object.fromEntries([2,3,4,5,6].map(n=>[n,train.filter(t=>t.n===n).length])),train,dev,held,allxor,short,coverage:[...coverage]},gradient,summary,gate,runs};
}
const receipt=basal05Diagnostic();
console.log(JSON.stringify(receipt,null,2));
