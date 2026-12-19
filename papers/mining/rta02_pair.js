"use strict";
function rta02Pair({roots=24,seeds=3,steps=480,offset=31000000,selfTest=true}={}) {
  const TRAIN=['parity2','parity3','majority','null'], TRANSFER=['parity4','and3','mux'], F=[...TRAIN,...TRANSFER], PRICE=.055;
  const sum=a=>a.reduce((s,x)=>s+x,0), avg=a=>sum(a)/a.length, dot=(a,b)=>sum(a.map((x,i)=>x*b[i]));
  function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return x/4294967296}}
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
  const bits=Array.from({length:4},(_,i)=>Array.from({length:16},(_,x)=>(x>>i)&1));
  const binary=(a,b,f)=>a.map((v,i)=>f(v,b[i]));
  function world(f,seed,source='policy'){
    const r=rng(seed), perm=shuffle([0,1,2,3],r), [a,b,c,d]=perm.map(i=>bits[i]);
    const y=a.map((v,i)=>({parity2:(v+b[i])%2,parity3:(v+b[i]+c[i])%2,majority:+(v+b[i]+c[i]>=2),null:d[i],parity4:(v+b[i]+c[i]+d[i])%2,and3:v*b[i]*c[i],mux:v*b[i]+(1-v)*c[i]})[f]);
    const p=bits.map(()=>.3+.4*r()); if(f==='null')p[perm[3]]=.03+.07*r();
    const prior=Array.from({length:16},(_,x)=>p.reduce((v,q,i)=>v*((x>>i)&1?q:1-q),1));
    const xor=(a,b)=>binary(a,b,(x,y)=>x^y), and=(a,b)=>binary(a,b,(x,y)=>x*y);
    let base=[a,b,c,d,xor(a,b),xor(xor(b,c),d),y];
    if(source==='A')base=[a,b,c,d,a,b,c];
    if(source==='B')base=[xor(a,b),xor(a,c),xor(xor(b,c),d),and(a,b),and(b,c),xor(xor(a,b),xor(c,d)),y];
    if(source==='C')base=base.map(()=>a.map(()=>+(r()<.5)));
    let lik=base.map(t=>{let e=.03+.21*r();return t.map(x=>e+x*(1-2*e))}),cost=base.map(()=>1+Math.floor(3*r()));
    cost[6]=3+Math.floor(2*r()); if(f==='null'&&source==='policy'){cost[3]=5;cost[6]=5}
    let order=shuffle([0,1,2,3,4,5,6],r);lik=order.map(i=>lik[i]);cost=order.map(i=>cost[i]);
    const budget=3+Math.floor(3*r()), penalty=1.2+1.2*r(), root=[0,0,budget], pm=new Map(),vm=new Map(),fm=new Map();
    let calls=0,features=0,pairMoments=0,singleMoments=0;const mm=new Map(),mp=new Map();
    const key=s=>s.join(',');
    function posterior(s){let k=key(s);if(pm.has(k))return pm.get(k);let q=prior.map((v,x)=>{for(let i=0;i<7;i++)if(s[0]>>i&1)v*=s[1]>>i&1?lik[i][x]:1-lik[i][x];return v});let z=sum(q);q=q.map(x=>x/z);pm.set(k,q);return q}
    function stop(s){let z=dot(posterior(s),y);return Math.max(0,z-penalty*(1-z),1-z-penalty*z)}
    function opts(s){return cost.map((c,i)=>i).filter(i=>!(s[0]>>i&1)&&cost[i]<=s[2])}
    function branches(s,i){let u=dot(posterior(s),lik[i]);return [[1-u,[s[0]|1<<i,s[1],s[2]-cost[i]]],[u,[s[0]|1<<i,s[1]|1<<i,s[2]-cost[i]]]]}
    function q(s,i,h){calls++;return -PRICE*cost[i]+sum(branches(s,i).map(([p,t])=>p*value(t,h-1)[0]))}
    function value(s,h){let k=key(s)+':'+h;if(vm.has(k))return vm.get(k);let v=stop(s),a=-1;if(h>0)for(let i of opts(s)){let z=q(s,i,h);if(z>v+1e-10){v=z;a=i}}let result=[v,a];vm.set(k,result);return result}
    function feat(s,i){let k=key(s)+':'+i;if(fm.has(k))return fm.get(k);features++;let p=posterior(s),t=lik[i],z=dot(p,y),u=dot(p,t),j=dot(p,binary(y,t,(a,b)=>a*b));
      let other=opts(s).filter(k=>k!==i&&cost[k]+cost[i]<=s[2]);
      let cov=[],yc=[],tri=[];for(let k of other){let w=lik[k],v=dot(p,w);cov.push(Math.abs(dot(p,binary(t,w,(a,b)=>a*b))-u*v));yc.push(Math.abs(dot(p,binary(y,w,(a,b)=>a*b))-z*v));tri.push(Math.abs(dot(p,y.map((a,x)=>(a-z)*(t[x]-u)*(w[x]-v)))))}
      let stats=a=>[Math.max(0,...a),a.length?avg(a):0];
      let x=[z,u,j,z*(1-z),u*(1-u),j-z*u,stop(s),s[2]/5,cost[i]/5,penalty/2.4,other.length/6,...stats(cov),...stats(yc),...stats(tri),-sum(p.map(x=>x*Math.log2(x)))/4];fm.set(k,x);return x}
    // Unnormalized Bayes terminal value for an observation event.
    function terminal(m,p){return Math.max(0,m-penalty*(p-m),p-m-penalty*m)}
    function singles(s){const k=key(s);if(mm.has(k))return mm.get(k);let p=posterior(s),z=dot(p,y),m=new Map();for(let i of opts(s)){let u=dot(p,lik[i]),j=dot(p,binary(y,lik[i],(a,b)=>a*b));m.set(i,[u,j]);singleMoments++}let out=[z,m];mm.set(k,out);return out}
    function one(s,i){let [z,m]=singles(s),[u,j]=m.get(i);return -PRICE*cost[i]+terminal(j,u)+terminal(z-j,1-u)}
    function joint(s,i,j){let k=key(s)+':'+Math.min(i,j)+':'+Math.max(i,j);if(mp.has(k))return mp.get(k);let p=posterior(s),ab=binary(lik[i],lik[j],(a,b)=>a*b),out=[dot(p,ab),dot(p,binary(y,ab,(a,b)=>a*b))];mp.set(k,out);pairMoments++;return out}
    function pairQ(s,i){let [z,m]=singles(s),[u,a]=m.get(i);
      let p0=1-u,p1=u,y0=z-a,y1=a,b0=terminal(y0,p0),b1=terminal(y1,p1);
      for(let j of opts(s)){if(i===j||cost[i]+cost[j]>s[2])continue;let [v,b]=m.get(j),[uv,ab]=joint(s,i,j);
        // Each branch may choose a different second test or stop.
        b0=Math.max(b0,terminal(b-ab,v-uv)+terminal(y0-b+ab,p0-v+uv)-p0*PRICE*cost[j]);
        b1=Math.max(b1,terminal(ab,uv)+terminal(y1-ab,p1-uv)-p1*PRICE*cost[j]);
      }return -PRICE*cost[i]+b0+b1}
    function pair(s,ids=opts(s)){let v=stop(s),a=-1;for(let i of ids.slice().sort((a,b)=>a-b)){let q=pairQ(s,i);if(q>v+1e-10){v=q;a=i}}return [v,a]}
    function aux(s,i){let br=branches(s,i);return [br[1][0],dot(posterior(br[0][1]),y),dot(posterior(br[1][1]),y)]}
    function evaluate(policy){let memo=new Map();function rec(s){let k=key(s);if(memo.has(k))return memo.get(k);let i=policy(api,s);if(i!==-1&&!opts(s).includes(i))throw Error('invalid action');let v=i===-1?stop(s):-PRICE*cost[i]+sum(branches(s,i).map(([p,t])=>p*rec(t)));memo.set(k,v);return v}let v=rec(root);return {value:v,qcalls:calls,features,states:memo.size,pairMoments,singleMoments}}
    const api={root,prior,y,posterior,opts,branches,q,value,stop,feat,aux,evaluate,one,pair,pairQ,counts:()=>[calls,features]};return api
  }
  function examples(n,seed,source='policy',aux=false,residual=false){let r=rng(seed^0x91abc), rows=[];for(let j=0;j<n;j++){let w=world(TRAIN[j%4],seed*100003+j,source),seen=new Set();for(let k=0;k<3;k++){let s=w.root;while(w.opts(s).length){let key=s.join(',');let ids=w.opts(s);if(!seen.has(key)){seen.add(key);for(let i of ids)rows.push([w.feat(s,i),aux?w.aux(s,i):[residual?w.q(s,i,2)-w.one(s,i):w.q(s,i,s[2])-w.stop(s)]])}let i=ids[Math.floor(r()*ids.length)],br=w.branches(s,i);s=br[+(r()<br[1][0])][1]}}}return shuffle(rows,r)}
  // One shared 24-unit tanh encoder, separate 3-target world-model and 1-target value heads.
  function model(seed){let r=rng(seed^0x72e1),H=24,D=18;let mat=(n,m)=>Array.from({length:n},()=>Array.from({length:m},()=>.12*(2*r()-1)));let W=mat(H,D),b=Array(H).fill(0),A=mat(3,H),a=Array(3).fill(0),V=mat(1,H),v=[0];
    function forward(x,aux){let h=W.map((w,i)=>Math.tanh(dot(w,x)+b[i])),M=aux?A:V,c=aux?a:v;return [h,M.map((w,i)=>dot(w,h)+c[i])]}
    function train(data,n,seed,aux){let r=rng(seed^0x8923),M=aux?A:V,c=aux?a:v,lr=.018;for(let it=0;it<n;it++){let dw=W.map(w=>w.map(()=>0)),db=b.map(()=>0),dm=M.map(w=>w.map(()=>0)),dc=c.map(()=>0);
      for(let k=0;k<16;k++){let [x,y]=data[Math.floor(r()*data.length)],[h,o]=forward(x,aux),e=o.map((p,i)=>(p-y[i])/o.length/16);for(let j=0;j<M.length;j++){dc[j]+=e[j];for(let i=0;i<H;i++)dm[j][i]+=e[j]*h[i]}for(let i=0;i<H;i++){let g=sum(e.map((v,j)=>v*M[j][i]))*(1-h[i]*h[i]);db[i]+=g;for(let j=0;j<D;j++)dw[i][j]+=g*x[j]}}
      for(let i=0;i<H;i++){b[i]-=lr*db[i];for(let j=0;j<D;j++)W[i][j]-=lr*dw[i][j]}for(let i=0;i<M.length;i++){c[i]-=lr*dc[i];for(let j=0;j<H;j++)M[i][j]-=lr*dm[i][j]}
    }}
    function policy(w,s){let a=-1,v=0;for(let i of w.opts(s)){let z=forward(w.feat(s,i),false)[1][0];if(z>v+1e-10){v=z;a=i}}return a}function rank(w,s){return w.opts(s).map(i=>[i,w.one(s,i)+Math.max(0,forward(w.feat(s,i),false)[1][0])]).sort((a,b)=>b[1]-a[1]||a[0]-b[0])}
    function residual(w,s){let r=rank(w,s);return r.length&&r[0][1]>w.stop(s)+1e-10?r[0][0]:-1}
    function screen(w,s,k){let ids=w.opts(s);if(!ids.length)return -1;let g=ids.slice().sort((a,b)=>w.one(s,b)-w.one(s,a)||a-b)[0];let order=[g,...rank(w,s).map(x=>x[0]).filter(i=>i!==g)].slice(0,k);return w.pair(s,order)[1]}
    return {train,policy,residual,screen}
  }
  const close=(a,b)=>Math.abs(a-b)<1e-9;
  if(selfTest){for(let f of F){let w=world(f,42),s=w.root;for(let i of w.opts(s)){let br=w.branches(s,i);if(!close(sum(br.map(x=>x[0])),1))throw Error('mass');let p=w.posterior(s);for(let x=0;x<16;x++)if(!close(p[x],sum(br.map(([z,t])=>z*w.posterior(t)[x]))))throw Error('posterior martingale');let q=w.counts()[0];if(w.feat(s,i).length!==18||q!==w.counts()[0])throw Error('feature leakage')}for(let i of w.opts(s)){if(!close(w.one(s,i),w.q(s,i,1))||!close(w.pairQ(s,i),w.q(s,i,2)))throw Error('moment equivalence')}let v=w.value(s,s[2])[0];if(!close(v,w.evaluate((w,s)=>w.value(s,s[2])[1]).value))throw Error('oracle')}if(JSON.stringify(examples(2,17))!==JSON.stringify(examples(2,17)))throw Error('nondeterminism')}
  let records=[],training=[];
  for(let j=0;j<seeds;j++){let seed=17+j,post=examples(48,seed,'policy',false,true),m=model(seed);m.train(post,steps,seed+1,false);
    let policies={greedy:(w,s)=>w.value(s,1)[1],depth2:(w,s)=>w.value(s,2)[1],pair:(w,s)=>w.pair(s)[1],
      residual:m.residual,greedy_top2:(w,s)=>w.pair(s,w.opts(s).slice().sort((a,b)=>w.one(s,b)-w.one(s,a)||a-b).slice(0,2))[1],
      learned_top2:(w,s)=>m.screen(w,s,2),learned_top3:(w,s)=>m.screen(w,s,3)};
    training.push({seed,arm:'residual',postRows:post.length,postSteps:steps});
    for(let fi=0;fi<F.length;fi++)for(let t=0;t<roots;t++){let f=F[fi],key=offset+7919*fi+1009*t,w=world(f,key),oracle=w.value(w.root,w.root[2])[0];for(let [arm,policy] of Object.entries(policies)){let z=world(f,key).evaluate(policy);if(z.value>oracle+1e-9)throw Error('oracle violation');records.push({seed,family:f,root:t,arm,...z,regret:Math.max(0,oracle-z.value)})}}
  }
  let summary=[];for(let [split,fs] of [['all',F],['transfer',TRANSFER]])for(let arm of [...new Set(records.map(r=>r.arm))]){let rr=records.filter(r=>r.arm===arm&&fs.includes(r.family));summary.push({split,arm,n:rr.length,...Object.fromEntries(['value','regret','qcalls','features','states','pairMoments','singleMoments'].map(k=>[k,avg(rr.map(r=>r[k]))]))})}
  let by=new Map();for(let r of records)if(TRANSFER.includes(r.family)){let k=r.family+':'+r.root;if(!by.has(k))by.set(k,{});let g=by.get(k);(g[r.arm]??=[]).push(r.value)}
  let contrasts={};for(let a of ['pair','residual','greedy_top2','learned_top2','learned_top3'])contrasts[a+'_minus_depth2']=[];contrasts.learned_top2_minus_greedy_top2=[];
  for(let g of by.values()){let v=a=>avg(g[a]);for(let a of ['pair','residual','greedy_top2','learned_top2','learned_top3'])contrasts[a+'_minus_depth2'].push(v(a)-v('depth2'));contrasts.learned_top2_minus_greedy_top2.push(v('learned_top2')-v('greedy_top2'))}
  let intervals={};for(let [k,v] of Object.entries(contrasts)){let r=rng(12423),draws=Array.from({length:5000},()=>avg(v.map(()=>v[Math.floor(r()*v.length)]))).sort((a,b)=>a-b);intervals[k]={mean:avg(v),interval:[draws[125],draws[4874]],roots:v.length}}
  return {config:{roots,seeds,steps,offset,selfTest},training,summary,intervals,records};
}
if(typeof module!=="undefined"){module.exports={rta02Pair};if(require.main===module){const args=Object.fromEntries(process.argv.slice(2).map(x=>{const [k,v]=x.replace(/^--/,"").split("=");return [k,Number(v)]}));const r=rta02Pair(args);console.log(JSON.stringify(r,null,2));}}
