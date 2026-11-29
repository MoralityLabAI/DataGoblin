// Fresh-root pre-compilation gate: decision uses family, menu size and expected reuse only.
import { mesh03 } from './mesh03.mjs';
import { writeFileSync } from 'node:fs';
export function economics(mesh03){
  const {roots}=mesh03(424242000,[16,32,64,128,256],[12,6,10],64,false,true);
  const horizons=[1,4,12,32,64], thresholds=[-.10,0,.025,.05,.10,.20];
  const key=m=>m.f+":"+m.n;
  const cost=(m,h)=>{const c=m.cases.slice(0,h);return {direct:c.reduce((s,x)=>s+x.direct.work,0),cached:c.reduce((s,x)=>s+x.ordered.work,0)+m.compileWork,compile:m.compileWork,accepted:c.filter(x=>x.ordered.accepted).length};};
  const output={schema:"dg-mesh03.economics.v1",evidence:"independent procedural roots; counted work proxy, including certificate compilation",seed:424242000,splitRoots:Object.fromEntries(Object.entries(roots).map(([k,v])=>[k,v.map(x=>x.root)])),horizons:{}};
  for(const h of horizons){
    const estimates={};
    for(const m of roots.train){const k=key(m),c=cost(m,h),v=estimates[k]??={direct:0,cached:0};v.direct+=c.direct;v.cached+=c.cached;}
    const learned=Object.fromEntries(Object.entries(estimates).map(([k,v])=>[k,(v.direct-v.cached)/v.direct]));
    const choose=(m,t)=>(learned[key(m)]??-1)>t;
    function agg(ms,t){
      const a={roots:ms.length,targets:ms.length*h,direct:0,alwaysCompile:0,preGated:0,rootOracle:0,compiledRoots:0,compilationWorkPaid:0,accepted:0};
      for(const m of ms){const c=cost(m,h),yes=choose(m,t);a.direct+=c.direct;a.alwaysCompile+=c.cached;a.preGated+=yes?c.cached:c.direct;a.rootOracle+=Math.min(c.direct,c.cached);a.compiledRoots+=Number(yes);a.compilationWorkPaid+=yes?c.compile:0;a.accepted+=yes?c.accepted:0;}
      return a;
    }
    const frozen=thresholds.reduce((best,t)=>agg(roots.dev,t).preGated<agg(roots.dev,best).preGated?t:best,thresholds[0]);
    const byFamily={},bySize={};
    for(const f of ["scheduling","finite_proof_repair","storyworld_resource"])byFamily[f]=agg(roots.confirm.filter(m=>m.f===f),frozen);
    for(const n of [16,32,64,128,256])bySize[n]=agg(roots.confirm.filter(m=>m.n===n),frozen);
    output.horizons[h]={threshold:frozen,learned,dev:agg(roots.dev,frozen),confirm:agg(roots.confirm,frozen),byFamily,bySize};
  }
  return output;
}
if (process.argv[1] && import.meta.url === new URL('file:' + process.argv[1]).href) {
  const out=process.argv[2]; if(!out) throw Error('usage: node mesh03_economics.mjs report.json');
  const report=economics(mesh03); writeFileSync(out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify(Object.fromEntries(Object.entries(report.horizons).map(([k,v])=>[k,v.confirm]))));
}
