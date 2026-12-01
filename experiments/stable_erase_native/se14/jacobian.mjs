// SE14-JAC-01: standalone synthetic math diagnostics. No checkpoints or external dependencies.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function se14Jacobian(){
 const seeds=[20271,70001,130003,190027],families=[{name:"constant",scale:0},{name:"weak",scale:.25},{name:"moderate",scale:1},{name:"stress",scale:4}],per=32;
 const check=(c,m)=>{if(!c)throw Error(m)},dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.sqrt(dot(a,a)),unit=a=>{const n=norm(a);return a.map(x=>x/n)},sigmoid=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x)),sum=a=>a.reduce((s,x)=>s+x,0);
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 const read=(s,k,v)=>Array.from({length:v},(_,j)=>sum(k.map((x,i)=>x*s[i*v+j])));
 function valueStep(y,p){
  const r=y.map((x,j)=>p.target[j]-p.alpha*x);
  const c=sigmoid(p.bias+p.u*norm(y)+p.v*norm(r));
  return y.map((x,j)=>p.alpha*x+c*r[j]);
 }
 function step(s,p){
  const y=read(s,p.k,p.target.length),r=y.map((x,j)=>p.target[j]-p.alpha*x);
  const c=sigmoid(p.bias+p.u*norm(y)+p.v*norm(r)),v=p.target.length;
  return s.map((x,i)=>p.alpha*x+c*p.k[Math.floor(i/v)]*r[i%v]);
 }
 function diagnostics(s,p){
  const y=read(s,p.k,p.target.length),r=y.map((x,j)=>p.target[j]-p.alpha*x),yn=norm(y),rn=norm(r);
  check(yn>1e-9&&rn>1e-9,"nonsmooth fixture");
  const logit=p.bias+p.u*yn+p.v*rn,c=sigmoid(logit),a=p.alpha*(1-c);
  const g=y.map((x,j)=>c*(1-c)*(p.u*x/yn-p.alpha*p.v*r[j]/rn)),gn=norm(g),d=dot(r,g);
  const off=rn*Math.sqrt(Math.max(0,gn*gn-(d/rn)**2));
  const readGain=g.length===1?Math.abs(a+d):.5*(Math.hypot(2*a+d,off)+Math.hypot(d,off));
  const fullGain=p.k.length>1?Math.max(p.alpha,readGain):readGain;
  const frozen=p.k.length>1?p.alpha:a;
  const triangle=Math.max(p.alpha,a+rn*gn);
  const L=(Math.abs(p.u)+p.alpha*Math.abs(p.v))/4;
  const localBound=R=>Math.max(p.alpha,p.alpha*(1-sigmoid(logit-4*L*R))+(rn+p.alpha*R)*L);
  return {c,y,r,g,a,readGain,fullGain,frozen,triangle,localBound};
 }
 // Independent cyclic Jacobi eigensolver for the finite-difference Gram.
 function spectral(M){
  const n=M.length,A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>sum(M.map(row=>row[i]*row[j]))));
  for(let sweep=0;sweep<60;sweep++){let big=0;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){
   const z=A[i][j];big=Math.max(big,Math.abs(z));if(Math.abs(z)<1e-13)continue;
   const t=(A[j][j]-A[i][i])/(2*z),q=(t>=0?1:-1)/(Math.abs(t)+Math.hypot(1,t)),c=1/Math.hypot(1,q),s=c*q;
   const ai=A[i][i],aj=A[j][j];A[i][i]=ai-q*z;A[j][j]=aj+q*z;A[i][j]=A[j][i]=0;
   for(let k=0;k<n;k++)if(k!==i&&k!==j){const u=A[k][i],v=A[k][j];A[k][i]=A[i][k]=c*u-s*v;A[k][j]=A[j][k]=s*u+c*v}
  }if(big<1e-11)break}
  return Math.sqrt(Math.max(0,...A.map((r,i)=>r[i])));
 }
 function finiteMatrix(s,p,h=1e-5){
  const n=s.length,M=Array.from({length:n},()=>Array(n).fill(0));for(let j=0;j<n;j++){const a=s.slice(),b=s.slice();a[j]+=h;b[j]-=h;const x=step(a,p),y=step(b,p);for(let i=0;i<n;i++)M[i][j]=(x[i]-y[i])/(2*h)}return M
 }
 function analyticJvp(s,p,d,q){
  const v=p.target.length,dy=read(d,p.k,v),dc=dot(q.g,dy),out=d.map((x,i)=>p.alpha*x+p.k[Math.floor(i/v)]*(dc*q.r[i%v]-p.alpha*q.c*dy[i%v]));
  return out
 }
 function fixture(f,seed,i){
  const R=rng(seed+1009*i),draw=()=>2*R()-1,K=2+Math.floor(4*R()),V=2+Math.floor(4*R()),k=unit(Array.from({length:K},draw)),s=Array.from({length:K*V},()=>2*draw()),target=Array.from({length:V},()=>3*draw()),alpha=i%3===0?.8:i%3===1?.95:1,
   u=f.scale*draw(),v=f.scale*draw(),y=read(s,k,V),r=y.map((x,j)=>target[j]-alpha*x),
   // Bias chosen to span active sigmoid regions at the sampled point.
   // This is deliberately a synthetic stress distribution, not checkpoint statistics.
   bias=2*draw()-u*norm(y)-v*norm(r);
  return {s,p:{alpha,k,target,u,v,bias},direction:unit(Array.from({length:K*V},draw))};
 }
 const results=families.map(f=>{
  let total=0,expFrozen=0,expFull=0,expRead=0,maxFull=0,maxJvpError=0,maxSigmaError=0,maxTriangleViolation=0,localChecks=0,maxLocalViolation=0,minDerivativeDistance=Infinity;
  const perSeed=[];
  for(const seed of seeds){let n=0,exp=0,fr=0,rd=0,max=0;
   for(let i=0;i<per;i++){
    const {s,p,direction}=fixture(f,seed,i),q=diagnostics(s,p),M=finiteMatrix(s,p),fd=M.map(row=>dot(row,direction)),j=analyticJvp(s,p,direction,q),err=norm(fd.map((x,i)=>x-j[i]))/Math.max(1,norm(j)),gain=spectral(M);
    check(err<2e-7&&Math.abs(gain-q.fullGain)<2e-6,"Jacobian mismatch");
    check(q.fullGain<=q.triangle+1e-10,"triangle bound");
    minDerivativeDistance=Math.min(minDerivativeDistance,norm(q.y),norm(q.r));
    total++;n++;exp+=+(q.fullGain>1+1e-8);fr+=+(q.frozen>1+1e-8);rd+=+(q.readGain>1+1e-8);max=Math.max(max,q.fullGain);
    maxJvpError=Math.max(maxJvpError,err);maxSigmaError=Math.max(maxSigmaError,Math.abs(gain-q.fullGain));maxTriangleViolation=Math.max(maxTriangleViolation,q.fullGain-q.triangle);
    // Sample perturbations inside an analytic ball bound; this is a
    // falsification check, not an exhaustive proof of the real-valued bound.
    for(const R of [.05,.25,1]){
     const z=s.map((x,i)=>x+R*direction[i]),h=diagnostics(z,p),b=q.localBound(R);
     check(h.fullGain<=b+1e-9,"ball gain bound");
     localChecks++;maxLocalViolation=Math.max(maxLocalViolation,h.fullGain-b);
    }
   }
   expFrozen+=fr;expFull+=exp;expRead+=rd;maxFull=Math.max(maxFull,max);perSeed.push({seed,n,exp_frozen:fr,exp_full:exp,exp_read:rd,max_full:max})
  }
  return {name:f.name,gate_scale:f.scale,fixtures:total,expansive_frozen:expFrozen,expansive_full:expFull,expansive_read:expRead,max_full_gain:maxFull,max_relative_jvp_error:maxJvpError,max_spectral_error:maxSigmaError,max_triangle_violation:maxTriangleViolation,local_ball_samples:localChecks,max_local_violation:maxLocalViolation,min_norm_away_from_nondifferentiability:minDerivativeDistance,perSeed}
 });
 // Exact-structure observation test: repeated identical frozen input,
 // alpha=1, scalar gate in (0,1), affine observation y -> sign(w·y+b).
 // The readout trajectory remains on the segment between current read and v.
 const halting={roots:0,initial_segment_admissions:0,segment_admissions:0,segment_errors:0,naive_two_admissions:0,naive_two_future_errors:0,naive_four_admissions:0,naive_four_future_errors:0,segment_mean_passes:0,first_naive_failure:null,checked_horizon:512};
 let segPass=0;
 for(const seed of seeds)for(let i=0;i<128;i++){
  const R=rng(seed+8707+i*101),draw=()=>2*R()-1,V=4,y0=Array.from({length:V},()=>2*draw()),target=Array.from({length:V},()=>2*draw()),w=unit(Array.from({length:V},draw)),offset=draw(),p={alpha:1,target,u:2*draw(),v:2*draw(),bias:-3+4*R()};
  const observe=y=>dot(w,y)+offset>=0?1:0,goal=observe(target),states=[y0];let y=y0;
  for(let t=1;t<=halting.checked_horizon;t++){y=valueStep(y,p);states.push(y)}
  const labels=states.map(observe),tail=labels.at(-1);halting.roots++;
  // Guard requires positive margin at both endpoints. Floating arithmetic
  // diagnostic only, exact arithmetic segment proof in the report.
  const eligible=z=>observe(z)===goal&&Math.min(Math.abs(dot(w,z)+offset),Math.abs(dot(w,target)+offset))>1e-9;
  let s=states.findIndex(eligible);if(s>=0){halting.segment_admissions++;halting.initial_segment_admissions+=+(s===0);segPass+=s;if(labels.slice(s).some(o=>o!==goal)){halting.segment_errors++;throw Error("segment mismatch")}}
  for(const length of [2,4]){const t=labels.findIndex((l,j)=>j>=length&&labels.slice(j-length,j+1).every(a=>a===l));if(t<0)continue;
   const bad=labels.slice(t).some(o=>o!==labels[t])||labels[t]!==goal;
   const prefix=length===2?"naive_two":"naive_four";halting[prefix+"_admissions"]++;halting[prefix+"_future_errors"]+=+bad;
   if(bad&&!halting.first_naive_failure)halting.first_naive_failure={seed,i,depth:t,label:labels[t],limiting_label:goal,observed_horizon_label:tail}
  }
 }
 halting.segment_mean_passes=segPass/halting.segment_admissions;
 return {schema:"se14-jacobian/v1",scope:"synthetic fixed-input scalar-gated aligned residual diagnostics",seeds,fixtures_per_seed_per_family:per,results,halting};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=se14Jacobian();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r,null,2));}
