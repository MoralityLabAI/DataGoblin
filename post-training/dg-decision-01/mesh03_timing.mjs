// Measured timings; no model inference. The deterministic work receipts remain separate.
import { mesh03 } from './mesh03.mjs';
import { performance } from 'node:perf_hooks';
import { writeFileSync } from 'node:fs';
export function timing(mesh03,clock,repetitions=3){
  mesh03(123456,[16,32],[2,1,2],16,false,true,clock);
  const seeds=[172370000,182370000,192370000].slice(0,repetitions);
  const trials=[];
  for(const seed of seeds){
    const {roots}=mesh03(seed,[16,32,64,128,256],[4,2,10],64,false,true,clock);
    const result={seed,horizons:{}};
    for(const h of [4,12,32,64]){
      const byFamily={};
      for(const f of ["scheduling","finite_proof_repair","storyworld_resource"]){
        const ms=roots.confirm.filter(x=>x.f===f);
        let direct=0,cached=0,compile=0;
        for(const m of ms){
          compile+=m.compileMs;
          for(const c of m.cases.slice(0,h)){direct+=c.directMs;cached+=c.orderedMs;}
        }
        byFamily[f]={directMs:direct,cachedMs:cached,compileMs:compile,includingCompileMs:cached+compile};
      }
      result.horizons[h]=byFamily;
    }
    trials.push(result);
  }
  return {schema:"dg-mesh03.timing.v1",evidence:"paired measured JS wall-clock; shared menu preparation and source solving excluded from both",trials};
}
if (process.argv[1] && import.meta.url === new URL('file:' + process.argv[1]).href) {
  const out=process.argv[2]; if(!out) throw Error('usage: node mesh03_timing.mjs report.json');
  const r=timing(mesh03,()=>performance.now());
  r.environment={node:process.version,arch:process.arch,platform:process.platform};
  writeFileSync(out,JSON.stringify(r,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify(r));
}
