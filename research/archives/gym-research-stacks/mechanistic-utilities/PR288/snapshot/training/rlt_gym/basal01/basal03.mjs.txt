// BASAL-03: frozen calibrated recovery pilot; CPU only.
export function basal03(){
  const N=10,H=20,T=6,epochs=18,lr=.003,seeds=[20261207,20261208,20261209,20261210],grid=[.125,.25,.375,.5,.75,1,1.5];
  const assert=(b,m)=>{if(!b)throw Error(m)};
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const vec=n=>new Float64Array(n),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),norm=a=>Math.sqrt(dot(a,a));
  function unit(a){const n=norm(a);assert(n>1e-12,"zero direction");return a.map(v=>v/n)}
  const dir=r=>unit(Float64Array.from({length:H},()=>2*r()-1));
  const yof=id=>Float64Array.from({length:N},(_,i)=>(id>>i)&1?1:-1);
  const noisy=(y,r)=>y.map(v=>v+(2*r()-1)*.2);
  const R=H*N,O=R+H*H,EB=O+N*H,RB=EB+H,OB=RB+H,P=OB+N;
  function init(r){const w=Float64Array.from({length:P},()=>.22*(2*r()-1));for(let i=0;i<H;i++)w[R+i*H+i]+=.85;w.fill(0,EB);return w}
  function affine(w,x,start,bias,n,m,tanh){const a=vec(n);for(let i=0;i<n;i++){let s=w[bias+i];for(let j=0;j<m;j++)s+=w[start+i*m+j]*x[j];a[i]=tanh?Math.tanh(s):s}return a}
  const enc=(w,x)=>affine(w,x,0,EB,H,N,true),step=(w,h)=>affine(w,h,R,RB,H,H,true),read=(w,h)=>affine(w,h,O,OB,N,H,false);
  function stateAt(w,x,t){let h=enc(w,x);for(let i=0;i<t;i++)h=step(w,h);return h}
  const targetDir=(w,h,bit)=>{const row=w.slice(O+bit*H,O+(bit+1)*H),sgn=read(w,h)[bit]>=0?1:-1;return unit(row).map(v=>-sgn*v)};
  function nullDir(w,d){const basis=[];for(let i=0;i<N;i++){let v=w.slice(O+i*H,O+(i+1)*H);for(const b of basis){const p=dot(v,b);v=v.map((x,j)=>x-p*b[j])}if(norm(v)>1e-10)basis.push(unit(v))}
    let v=d.slice();for(const b of basis){const p=dot(v,b);v=v.map((x,j)=>x-p*b[j])}return unit(v)}
  function lossGrad(w,x,y,delta,grad){
    const raw=[enc(w,x)],h=[raw[0]],dh=Array.from({length:T+1},()=>vec(H)),g=grad?vec(P):null;
    for(let t=1;t<=T;t++){raw[t]=step(w,h[t-1]);h[t]=t===2&&delta?raw[t].map((v,j)=>v+delta[j]):raw[t]}
    let loss=0;
    for(let t=1;t<=T;t++){
      const wt=(t===T?.5:.1)/N,z=read(w,h[t]);
      for(let i=0;i<N;i++){const m=y[i]*z[i];loss+=wt*(Math.max(0,-m)+Math.log1p(Math.exp(-Math.abs(m))));
        if(g){const d=-wt*y[i]/(1+Math.exp(m));g[OB+i]+=d;for(let j=0;j<H;j++){g[O+i*H+j]+=d*h[t][j];dh[t][j]+=d*w[O+i*H+j]}}}
    }
    if(g){for(let t=T;t>=1;t--)for(let i=0;i<H;i++){const d=dh[t][i]*(1-raw[t][i]*raw[t][i]);g[RB+i]+=d;for(let j=0;j<H;j++){g[R+i*H+j]+=d*h[t-1][j];dh[t-1][j]+=d*w[R+i*H+j]}}
      for(let i=0;i<H;i++){const d=dh[0][i]*(1-raw[0][i]*raw[0][i]);g[EB+i]+=d;for(let j=0;j<N;j++)g[i*N+j]+=d*x[j]}}
    return {loss,g};
  }
  function gradCheck(){const r=rng(934),w=init(r),y=yof(723),x=noisy(y,r),d=dir(r).map(v=>v*.5);let worst=0;
    for(const delta of [null,d]){const g=lossGrad(w,x,y,delta,true).g;for(const i of [0,41,R-1,R,R+177,O-1,O,O+63,EB-1,EB,RB-1,RB,OB-1,OB,P-1]){const old=w[i],e=1e-5;w[i]=old+e;const a=lossGrad(w,x,y,delta,false).loss;w[i]=old-e;const b=lossGrad(w,x,y,delta,false).loss;w[i]=old;worst=Math.max(worst,Math.abs(g[i]-(a-b)/(2*e)))}}
    assert(worst<1e-7,"gradient");return worst}
  const groups=shuffle(Array.from({length:512},(_,i)=>i),rng(317593));
  const words=gs=>gs.flatMap(g=>[2*g,2*g+1]),train=words(groups.slice(0,128)),dev=words(groups.slice(128,176)),test=words(groups.slice(176,240));
  assert(new Set([...train,...dev,...test]).size===480,"split");
  const arms=["A","B","C","D"];
  function fit(w,seed,arm){const r=rng(seed^0x9e3779b9),m=vec(P),v=vec(P);let updates=0,corrupt=0,targets=0,loss=0;
    for(let ep=0;ep<epochs;ep++){loss=0;for(const id of shuffle(train.slice(),r)){
      const y=yof(id),x=noisy(y,r),random=dir(r),bit=Math.floor(r()*N),use=r()<.5,coin=r()<.5;
      let delta=null;
      if(arm!=="A"&&use){const h=stateAt(w,x,2),target=arm==="C"||(arm==="D"&&coin),d=target?targetDir(w,h,bit):random;
        delta=d.map(v=>v*.5*norm(h));corrupt++;targets+=Number(target)}
      const {loss:l,g}=lossGrad(w,x,y,delta,true);loss+=l;updates++;
      const b1=1-.9**updates,b2=1-.999**updates;for(let i=0;i<P;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];w[i]-=lr*m[i]/b1/(Math.sqrt(v[i]/b2)+1e-8)}
    }}
    assert(w.every(Number.isFinite),"weights");return {updates,corrupt,targets,last_epoch_loss:loss/train.length};
  }
  function cases(ids,seed){const r=rng(seed);return ids.map(id=>{const y=yof(id),x=noisy(y,r),d=dir(r),bit=Math.floor(r()*N);return {id,y,x,d,bit}})}
  const correct=(z,y)=>Array.from(z,(v,i)=>Number((v>=0?1:-1)===y[i]));
  function calibrate(w,cs,at){const rates=grid.map(r=>({ratio:r,n:0,damage:0}));for(const {y,x,bit} of cs){const h=stateAt(w,x,at),z=read(w,h);if(!correct(z,y)[bit])continue;const d=targetDir(w,h,bit);for(const q of rates){const hp=h.map((v,j)=>v+q.ratio*norm(h)*d[j]);q.n++;q.damage+=1-correct(read(w,hp),y)[bit]}}
    const best=rates.slice().sort((a,b)=>Math.abs(a.damage/(a.n||1)-.5)-Math.abs(b.damage/(b.n||1)-.5)||a.ratio-b.ratio)[0];return {ratio:best.ratio,grid:rates}}
  function evaluate(w,cs,at,ratio){const kinds=["clean","target","random","null"],visits=[0,1,6-at,10-at].filter((v,i,a)=>a.indexOf(v)===i).sort((a,b)=>a-b);
    const rows=[];let maxNormError=0,maxNullChange=0,donorMismatch=0,donorJointCorrect=0;
    for(const {id,y,x,d,bit} of cs){
      const h=stateAt(w,x,at),z=read(w,h),dose=ratio*norm(h),target=targetDir(w,h,bit),nul=nullDir(w,d);
      const ds={clean:vec(H),target:target.map(v=>v*dose),random:d.map(v=>v*dose),null:nul.map(v=>v*dose)};
      const hs=Object.fromEntries(kinds.map(k=>[k,h.map((v,j)=>v+ds[k][j])]));
      for(const k of kinds.slice(1))maxNormError=Math.max(maxNormError,Math.abs(norm(ds[k])-dose));
      maxNullChange=Math.max(maxNullChange,...read(w,hs.null).map((v,j)=>Math.abs(v-z[j])));
      const initialDamage=correct(z,y)[bit]&&!correct(read(w,hs.target),y)[bit];
      const row={id,bit,initialDamage:Number(initialDamage),dose,curves:{},target_sustained_from_endpoint:0};
      let sustained=true;
      for(let t=0;t<=10-at;t++){
        const c=Object.fromEntries(kinds.map(k=>[k,correct(read(w,hs[k]),y)]));
        if(visits.includes(t))row.curves[t]=Object.fromEntries(kinds.map(k=>[k,{exact:Number(c[k].every(Boolean)),selected:c[k][bit],bits:c[k].reduce((a,b)=>a+b,0)}]));
        if(t>=6-at&&!c.target[bit])sustained=false;
        if(t<10-at)for(const k of kinds)hs[k]=step(w,hs[k]);
      }
      row.target_sustained_from_endpoint=Number(initialDamage&&sustained);
      // Same jitter, opposite low bit, genuine reachable donor at identical visit.
      const yd=yof(id^1),xd=x.map((v,j)=>v-y[j]+yd[j]),hd=stateAt(w,xd,at);
      let recipient=hd.slice(),donor=hd.slice();for(let t=at;t<6;t++){recipient=step(w,recipient);donor=step(w,donor)}
      const zr=read(w,recipient),zd=read(w,donor);
      donorMismatch+=Number(zr.some((v,j)=>v!==zd[j]));
      donorJointCorrect+=Number(correct(zr,y).every(Boolean)&&correct(zd,yd).every(Boolean));
      row.donor={recipient_exact:Number(correct(zr,y).every(Boolean)),own_exact:Number(correct(zd,yd).every(Boolean))};
      rows.push(row);
    }
    assert(maxNullChange<1e-9&&maxNormError<1e-9,"patch closure");assert(!donorMismatch&&!donorJointCorrect,"donor witness");
    const n=rows.length,damaged=rows.reduce((s,r)=>s+r.initialDamage,0),curves={};
    for(const t of visits)curves[t]=Object.fromEntries(kinds.map(k=>[k,{exact:rows.reduce((s,r)=>s+r.curves[t][k].exact,0)/n,
      selected:rows.reduce((s,r)=>s+r.curves[t][k].selected,0)/n,bits:rows.reduce((s,r)=>s+r.curves[t][k].bits,0)/(n*N),
      conditional_selected:damaged?rows.reduce((s,r)=>s+r.initialDamage*r.curves[t][k].selected,0)/damaged:null}]));
    return {at,ratio,n,damaged,curves,sustained:rows.reduce((s,r)=>s+r.target_sustained_from_endpoint,0),maxNormError,maxNullChange,
      donor:{output_mismatches:donorMismatch,joint_correct:donorJointCorrect,recipient_exact:rows.reduce((s,r)=>s+r.donor.recipient_exact,0),own_exact:rows.reduce((s,r)=>s+r.donor.own_exact,0)},rows};
  }
  const gradient=gradCheck(),runs=[];
  for(const seed of seeds){const initial=init(rng(seed^0x243f6a88)),dc=cases(dev,seed^0x85ebca6b),tc=cases(test,seed^0xb7e15162);
    for(const arm of arms){const w=initial.slice(),training=fit(w,seed,arm),evals=[];
      for(const at of [2,4]){const cal=calibrate(w,dc,at),fixed=evaluate(w,tc,at,.5),calibrated=cal.ratio===.5?fixed:evaluate(w,tc,at,cal.ratio);evals.push({at,cal,fixed,calibrated})}
      runs.push({seed,arm,training,evals});
    }
  }
  const summary={};
  for(const arm of arms){const rr=runs.filter(x=>x.arm===arm);summary[arm]={};
    for(const at of [2,4]){const e=rr.map(r=>r.evals.find(x=>x.at===at)),out={};
      for(const mode of ["fixed","calibrated"]){const s=e.map(x=>x[mode]),t=6-at,avg=f=>s.reduce((a,x)=>a+f(x),0)/s.length,damaged=s.reduce((a,x)=>a+x.damaged,0);
        out[mode]={clean:avg(x=>x.curves[t].clean.exact),target:avg(x=>x.curves[t].target.exact),random:avg(x=>x.curves[t].random.exact),null:avg(x=>x.curves[t].null.exact),
          initial_damage:avg(x=>x.damaged/x.n),conditional_selected:damaged?s.reduce((a,x)=>a+(x.curves[t].target.conditional_selected??0)*x.damaged,0)/damaged:null,
          sustained:damaged?s.reduce((a,x)=>a+x.sustained,0)/damaged:null,ratios:s.map(x=>x.ratio),
          donor_joint_correct:s.reduce((a,x)=>a+x.donor.joint_correct,0),donor_own_exact:avg(x=>x.donor.own_exact/x.n),max_null_change:Math.max(...s.map(x=>x.maxNullChange))};
      }summary[arm][at]=out;
    }
  }
  const gates={};for(const arm of arms.slice(1)){gates[arm]={};for(const at of [2,4]){const x=summary[arm][at].fixed,b=summary.A[at].fixed,clean=x.clean-b.clean,target=x.target-b.target;gates[arm][at]={clean_delta:clean,target_delta:target,pass:clean>=-.05&&target>=.10}}gates[arm].both=gates[arm][2].pass&&gates[arm][4].pass}
  return {schema:"basal03.receipt.v1",scope:"public CPU toy RNN exploratory screening",config:{N,H,T,P,epochs,lr,seeds,grid,train,dev,test},gradient,summary,gates,runs};
}
const receipt=basal03();
if(process.argv.includes("--check")&&JSON.stringify(receipt)!==JSON.stringify(basal03()))throw Error("replay mismatch");
console.log(JSON.stringify(receipt,null,2));
