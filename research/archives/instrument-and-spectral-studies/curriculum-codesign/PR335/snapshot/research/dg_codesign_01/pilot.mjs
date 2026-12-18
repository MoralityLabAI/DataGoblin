// DG-CODESIGN-01: offline public synthetic schedule smoke; no dependencies.
function pilot(){
  "use strict";
  const V=8,F=97,B=8,LR=.20,roots=[11,23,37,53,71,89];
  function assert(ok,msg){if(!ok)throw Error(msg)}
  function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
  function batchData(seed){
    const r=rng(seed),rows=[];
    for(let j=0;j<96;j++){
      const records=[];
      for(let k=0;k<B;k++){
        const t=j<64?0:1+Math.floor(r()*2);
        let a,b;
        do{a=Math.floor(r()*4);b=Math.floor(r()*4)}while((a+b)%4===0);
        records.push([t,a+3,b+3,(t===2?b:a)+3]);
      }
      rows.push({id:j,records,kind:j<64?"plain":"instruction"});
    }
    return rows;
  }
  function schedule(arm){
    const range=(a,b)=>Array.from({length:b-a},(_,i)=>a+i);
    if(arm==="A")return range(0,96);
    const prefix=arm==="B"?range(0,40):[];
    const p=arm==="B"?40:0, n=64-p;
    for(let i=0;i<n;i++){
      prefix.push(p+i);
      const lo=Math.floor(i*24/n), hi=Math.floor((i+1)*24/n);
      for(let j=lo;j<hi;j++)prefix.push(64+j);
    }
    return prefix.concat(range(88,96));
  }
  function feat(row,q){
    const a=[0];
    for(let j=0;j<3;j++){
      const z=j<q?row[j]:7;
      a.push(1+j*V+z);
      if(q>0)a.push(25+row[0]*24+j*V+z);
    }
    return a;
  }
  function forward(w,row,q){
    const f=feat(row,q),p=Array(V).fill(0);
    for(let v=0;v<V;v++)for(const x of f)p[v]+=w[v*F+x];
    const m=Math.max(...p);let z=0;
    for(let v=0;v<V;v++){p[v]=Math.exp(p[v]-m);z+=p[v]}
    return [f,p.map(x=>x/z)];
  }
  function grad(w,records,kind){
    const g=new Float64Array(V*F);
    for(const row of records)for(let q=0;q<4;q++){
      const [f,p]=forward(w,row,q),mask=kind==="plain"||q===3?1:0;
      for(let v=0;v<V;v++){
        const d=mask*(p[v]-(v===row[q]?1:0))/(B*4);
        for(const x of f)g[v*F+x]+=d;
      }
    }
    return g;
  }
  function evaluate(w){
    const lanes=[{n:0,correct:0,ce:0},{n:0,correct:0,ce:0},{n:0,correct:0,ce:0}];
    let plainCE=0;
    for(let t=0;t<3;t++)for(let a=0;a<4;a++)for(let b=0;b<4;b++){
      if((a+b)%4!==0)continue;
      const row=[t,a+3,b+3,(t===2?b:a)+3],p=forward(w,row,3)[1],l=lanes[t];
      l.n++;l.correct+=Number(p.indexOf(Math.max(...p))===row[3]);l.ce-=Math.log(p[row[3]]);
      if(t===0)for(let q=0;q<4;q++)plainCE-=Math.log(forward(w,row,q)[1][row[q]]);
    }
    return {instruction_acc:(lanes[1].correct+lanes[2].correct)/8,instruction_ce:(lanes[1].ce+lanes[2].ce)/8,plain_acc:lanes[0].correct/4,plain_ce:plainCE/16};
  }
  function run(root,arm){
    const rows=batchData(root),order=schedule(arm),r=rng(root+1000),w=Float64Array.from({length:V*F},()=>.02*(r()-.5));
    let before;
    const seen=[];
    for(let j=0;j<order.length;j++){
      const row=rows[order[j]],g=grad(w,row.records,row.kind);
      for(let i=0;i<w.length;i++)w[i]-=LR*g[i];
      seen.push(row.id);
      if(j===87)before=evaluate(w);
    }
    return {root,arm,before,after:evaluate(w)};
  }
  let checks=0;
  const check=(ok,msg)=>{assert(ok,msg);checks++};
  for(const arm of ["A","B","C"]){
    const s=schedule(arm);
    check(s.length===96&&new Set(s).size===96&&s.every(x=>x>=0&&x<96),"matched batch IDs");
    check(s.slice(88).join(",")==="88,89,90,91,92,93,94,95","common suffix");
    check(s.reduce((n,x)=>n+(x<64?32:8),0)===2304,"supervised positions");
    check(s.length*B*4===3072,"processed positions");
  }
  const w=new Float64Array(V*F),rows=batchData(11);
  check(rows.every(b=>b.records.every(x=>(x[1]+x[2]-6)%4!==0)),"held-out pairs excluded");
  const g=grad(w,rows[64].records,"instruction");
  check(g.every(Number.isFinite)&&g.some(x=>x!==0),"finite nonzero gradient");
  // Feature indices for positions beyond available prefix use sentinel 7.
  // Type-specific sentinel feature at position 2 appears only before answer prediction.
  check([1,2].every(t=>Array.from({length:V},(_,v)=>g[v*F+25+t*24+2*V+7]).every(x=>x===0)),"prompt-only feature gradients exactly zero");
  const p=forward(w,[1,3,4,3],3)[1];
  check(p.every(x=>x===1/V),"uniform zero-logit prediction");
  // Central finite difference of fixed-denominator masked loss.
  const idx=g.findIndex(x=>Math.abs(x)>1e-7);
  const loss=()=>rows[64].records.reduce((s,row)=>s-Math.log(forward(w,row,3)[1][row[3]])/(B*4),0);
  w[idx]=1e-5;const plus=loss();w[idx]=-1e-5;const minus=loss();w[idx]=0;
  check(Math.abs((plus-minus)/2e-5-g[idx])<1e-9,"masked gradient finite difference");
  const result=roots.flatMap(r=>["A","B","C"].map(a=>run(r,a)));
  check(JSON.stringify(run(11,"A"))===JSON.stringify(result[0]),"exact deterministic replay");
  const summary={};
  for(const arm of ["A","B","C"]){
    const rs=result.filter(x=>x.arm===arm);
    summary[arm]={};
    for(const phase of ["before","after"]){
      summary[arm][phase]={};
      for(const k of Object.keys(rs[0][phase]))summary[arm][phase][k]=rs.reduce((s,x)=>s+x[phase][k],0)/rs.length;
    }
  }
  return {checks,roots,summary,result};
}
console.log(JSON.stringify(pilot(), null, 2));
