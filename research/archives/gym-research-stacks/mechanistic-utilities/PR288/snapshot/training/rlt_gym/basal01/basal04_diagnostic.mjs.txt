// BASAL-04 post-result diagnostic. Derived from basal04.mjs at 6bd8893; original frozen protocol unchanged.
export function basal04Diagnostic(scenario) {
  const N=8,H=16,T=6,W=106,epochs=12,lr=.003,seeds=[20261211,20261212,20261213],caps=[4,8],arches=["recurrent","direct"],arms=["clean","mixed"];
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const vec=n=>new Float64Array(n);
  const bits=id=>Float64Array.from({length:N},(_,i)=>(id>>i)&1?1:-1);
  const code=id=>((id^(id>>4))&15)|(id&240);
  const mask=b=>(1<<b)-1;
  const anchor=(id,b)=>Float64Array.from({length:N},(_,i)=>i<b?((id>>i)&1?1:-1):0);
  const xs=Array.from({length:256},(_,i)=>bits(i));
  const upper=shuffle(Array.from({length:16},(_,i)=>i),rng(41204));
  const words=gs=>gs.flatMap(g=>Array.from({length:16},(_,i)=>16*g+i));
  let train,dev,test;
  if(scenario==="seen"){
    train=words(upper.slice(0,8));dev=words(upper.slice(8,12));test=words(upper.slice(0,4));
    assert(test.every(y=>train.includes(y)),"seen split");
  }else if(scenario==="balanced"){
    const r=rng(41205);train=[];dev=[];test=[];
    for(let hi=0;hi<16;hi++){
      const lo=shuffle(Array.from({length:16},(_,i)=>16*hi+i),r);
      train.push(...lo.slice(0,8));dev.push(...lo.slice(8,12));test.push(...lo.slice(12));
    }
    assert(new Set([...train,...dev,...test]).size===256,"balanced split");
  }else throw Error("bad scenario");
  assert(new Set(Array.from({length:256},(_,i)=>code(i))).size===256,"code invertibility");
  const rs={E:0,EB:128,R:144,RB:528,O:544,OB:672,P:680};
  const ds={E:0,EB:16*W,O:17*W,OB:25*W,P:25*W+8};
  const param=arch=>arch==="recurrent"?rs.P:ds.P;
  function init(arch,r){const w=Float64Array.from({length:param(arch)},()=>.22*(2*r()-1));
    if(arch==="recurrent"){for(let i=0;i<H;i++)w[rs.R+i*(H+N)+i]+=.85;for(const [s,n] of [[rs.EB,H],[rs.RB,H],[rs.OB,N]])w.fill(0,s,s+n)}
    else{w.fill(0,ds.EB,ds.EB+W);w.fill(0,ds.OB,ds.OB+N)}
    return w;
  }
  function affine(w,x,s,b,n,m,tanh){const a=vec(n);for(let i=0;i<n;i++){let z=w[b+i];for(let j=0;j<m;j++)z+=w[s+i*m+j]*x[j];a[i]=tanh?Math.tanh(z):z}return a}
  function join(a,b){const x=vec(a.length+b.length);x.set(a);x.set(b,a.length);return x}
  function forward(arch,w,x,da,ra){
    if(arch==="direct"){const inp=join(x,ra),h=affine(w,inp,ds.E,ds.EB,W,2*N,true);return {inp,h,z:affine(w,h,ds.O,ds.OB,N,W,false)}}
    const h=[affine(w,x,rs.E,rs.EB,H,N,true)],inp=[];
    for(let t=1;t<=T;t++){inp[t]=join(h[t-1],t<=2?da:ra);h[t]=affine(w,inp[t],rs.R,rs.RB,H,H+N,true)}
    return {inp,h,z:affine(w,h[T],rs.O,rs.OB,N,H,false)};
  }
  function lossGrad(arch,w,x,da,ra,y,grad){
    const {inp,h,z}=forward(arch,w,x,da,ra),g=grad?vec(w.length):null,dz=vec(N);let loss=0;
    for(let i=0;i<N;i++){const m=y[i]*z[i];loss+=(Math.max(0,-m)+Math.log1p(Math.exp(-Math.abs(m))))/N;dz[i]=-y[i]/(N*(1+Math.exp(m)))}
    if(!g)return {loss};
    const s=arch==="direct"?ds:rs,width=arch==="direct"?W:H,last=arch==="direct"?h:h[T];let dh=vec(width);
    for(let i=0;i<N;i++){g[s.OB+i]+=dz[i];for(let j=0;j<width;j++){g[s.O+i*width+j]+=dz[i]*last[j];dh[j]+=dz[i]*w[s.O+i*width+j]}}
    if(arch==="direct"){for(let i=0;i<W;i++){const d=dh[i]*(1-h[i]*h[i]);g[ds.EB+i]+=d;for(let j=0;j<2*N;j++)g[ds.E+i*2*N+j]+=d*inp[j]}}
    else{
      for(let t=T;t>=1;t--){const prev=vec(H);for(let i=0;i<H;i++){const d=dh[i]*(1-h[t][i]*h[t][i]);g[rs.RB+i]+=d;const p=rs.R+i*(H+N);for(let j=0;j<H+N;j++){g[p+j]+=d*inp[t][j];if(j<H)prev[j]+=d*w[p+j]}}dh=prev}
      for(let i=0;i<H;i++){const d=dh[i]*(1-h[0][i]*h[0][i]);g[rs.EB+i]+=d;for(let j=0;j<N;j++)g[rs.E+i*N+j]+=d*x[j]}
    }
    return {loss,g};
  }
  function gradientCheck(arch){const r=rng(932),w=init(arch,r),x=xs[91],y=xs[77],da=anchor(code(91),4),ra=anchor(code(77),4),s=arch==="direct"?ds:rs;
    let max=0;const g=lossGrad(arch,w,x,da,ra,y,true).g;
    for(const i of [...new Set([0,13,s.EB-1,s.EB,s.O-1,s.O,s.O+23,s.OB-1,s.OB,s.P-1,...(arch==="recurrent"?[rs.R,rs.R+55,rs.RB]:[])])]){
      const old=w[i],e=1e-5;w[i]=old+e;const a=lossGrad(arch,w,x,da,ra,y,false).loss;w[i]=old-e;const b=lossGrad(arch,w,x,da,ra,y,false).loss;w[i]=old;max=Math.max(max,Math.abs(g[i]-(a-b)/(2*e)))}
    assert(max<1e-7,"gradient check "+arch);return max;
  }
  function fit(arch,w,b,arm,seed){const r=rng(seed^0x9e3779b9),m=vec(w.length),v=vec(w.length),aa=xs.map((_,id)=>anchor(code(id)&mask(b),b));let updates=0,attempts=0,changed=0,loss=0;
    for(let ep=0;ep<epochs;ep++){loss=0;for(const id of shuffle(train.slice(),r)){
      const repair=r()<.5,low=Math.floor(r()*16),donor=arm==="mixed"&&repair?(id&240)|low:id;
      attempts+=Number(arm==="mixed"&&repair);changed+=Number(donor!==id);
      const q=lossGrad(arch,w,xs[donor],aa[donor],aa[id],xs[id],true);loss+=q.loss;updates++;
      const c1=1-.9**updates,c2=1-.999**updates;
      for(let i=0;i<w.length;i++){const d=q.g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=lr*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8)}
    }}
    assert(w.every(Number.isFinite),"nonfinite");return {updates,repair_attempts:attempts,changed_donors:changed,last_epoch_loss:loss/train.length};
  }
  const modes=["intact","erased","donor"],channels=["partial","full"];
  function obs(y,d,b,mode){return mode==="erased"?-1:code(mode==="intact"?y:d)&mask(b)}
  function pairs(channel){return test.flatMap(y=>(channel==="partial"?Array.from({length:16},(_,i)=>(y&240)|i):test).map(d=>[y,d]))}
  const world=Object.fromEntries(channels.map(c=>[c,pairs(c)]));
  function oracle(b,channel,mode){const counts=new Map();let n=0;for(const [y,d] of world[channel]){
      const k=d*257+obs(y,d,b,mode)+1;let row=counts.get(k);if(!row){row=new Map();counts.set(k,row)}row.set(y,(row.get(y)||0)+1);n++;
    }
    let successes=0;const dec=new Map();for(const [key,row] of counts){let best=-1,max=-1;for(const [y,c] of row)if(c>max||(c===max&&y<best)){best=y;max=c}dec.set(key,best);successes+=max}
    let replay=0;for(const [y,d] of world[channel])replay+=Number(dec.get(d*257+obs(y,d,b,mode)+1)===y);
    assert(replay===successes,"oracle replay");const expected=mode!=="intact"?(channel==="partial"?new Set(test.map(y=>y>>4)).size/test.length:1/test.length):channel==="partial"?1:new Set(test.map(y=>code(y)&mask(b))).size/test.length;
    assert(successes/n===expected,"ceiling mismatch");return {n,successes,accuracy:successes/n,observations:counts.size};
  }
  const ceilings={};for(const b of caps){ceilings[b]={};for(const c of channels){ceilings[b][c]={};for(const m of modes)ceilings[b][c][m]=oracle(b,c,m)}}
  const pop=Array.from({length:256},(_,i)=>i.toString(2).replace(/0/g,"").length);
  function evaluate(arch,w,b){
    const aa=xs.map((_,id)=>anchor(code(id)&mask(b),b)),cache=new Map(),az=vec(N);
    function predict(d,a){const key=d*257+a+1;if(!cache.has(key)){const z=forward(arch,w,xs[d],aa[d],a<0?az:anchor(a,b)).z;let p=0;for(let i=0;i<N;i++)if(z[i]>=0)p|=1<<i;cache.set(key,p)}return cache.get(key)}
    function score(ps,mode){const by_target=Object.fromEntries(test.map(y=>[y,{n:0,exact:0,bits:0}]));let n=0,exact=0,bit=0;
      for(const [y,d] of ps){const p=predict(d,obs(y,d,b,mode)),ok=Number(y===p),bc=N-pop[y^p];n++;exact+=ok;bit+=bc;const row=by_target[y];row.n++;row.exact+=ok;row.bits+=bc}
      return {n,exact,accuracy:exact/n,bit_accuracy:bit/(N*n),by_target};
    }
    const results={clean:score(test.map(y=>[y,y]),"intact")};
    for(const c of channels){results[c]={};for(const m of modes){const s=score(world[c],m);assert(s.exact<=ceilings[b][c][m].successes,"learned exceeds Bayes");results[c][m]=s}}
    return results;
  }
  const gradient=Object.fromEntries(arches.map(a=>[a,gradientCheck(a)])),runs=[];
  for(const seed of seeds)for(const arch of arches){const initial=init(arch,rng(seed^0x243f6a88));for(const b of caps)for(const arm of arms){const w=initial.slice(),training=fit(arch,w,b,arm,seed);runs.push({seed,arch,b,arm,training,evaluation:evaluate(arch,w,b)})}}
  const summary={};for(const arch of arches){summary[arch]={};for(const b of caps){summary[arch][b]={};for(const arm of arms){const rr=runs.filter(r=>r.arch===arch&&r.b===b&&r.arm===arm),avg=f=>rr.reduce((s,r)=>s+f(r),0)/rr.length;
    summary[arch][b][arm]={clean:avg(r=>r.evaluation.clean.accuracy),partial:Object.fromEntries(modes.map(m=>[m,avg(r=>r.evaluation.partial[m].accuracy)])),full:Object.fromEntries(modes.map(m=>[m,avg(r=>r.evaluation.full[m].accuracy)]))};
  }}}
  const gates={};for(const arch of arches){gates[arch]={};for(const b of caps){const s=summary[arch][b],clean=s.mixed.clean-s.clean.clean,repair=s.mixed.partial.intact-s.clean.partial.intact;gates[arch][b]={clean_delta:clean,repair_delta:repair,pass:clean>=-.05&&repair>=.10}}}
  return {schema:"basal04.diagnostic.v1",scope:"post-result exploratory diagnostic",scenario,config:{seeds,caps,arches,arms,epochs,lr,train,dev,test,parameters:{recurrent:rs.P,direct:ds.P},linear_macs:{recurrent:2560,direct:2544}},gradient,ceilings,summary,gates,runs};
}
const results=[basal04Diagnostic("seen"),basal04Diagnostic("balanced")];
console.log(JSON.stringify(results,null,2));
