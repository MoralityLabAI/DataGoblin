import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {ldt11} from './budget_control.mjs';
import {campaign} from './upstream_ldt_comp.mjs';

function scoreActions(packets,answers){
  const valid=new Map(packets.map(p=>[p.gold.id,p])),by=new Map();
  for(const a of answers){if(!valid.has(a.id)||by.has(a.id))throw Error("unknown or duplicate id: "+a.id);by.set(a.id,a)}
  const result={total:packets.length,submitted:0,legal:0,optimal:0,explanations:0,mean_regret_on_legal:null,per_family:{}};
  let regret=0;
  for(const p of packets){const a=by.get(p.gold.id),g=p.gold,f=p.public.family,x=result.per_family[f]??={total:0,submitted:0,legal:0,optimal:0};x.total++;if(!a)continue;result.submitted++;x.submitted++;
    if(typeof a.explanation==="string"&&a.explanation.trim())result.explanations++;
    if(typeof a.action!=="string"||!Object.hasOwn(g.action_value_nums,a.action))continue;
    result.legal++;x.legal++;if(g.optimal_actions.includes(a.action)){result.optimal++;x.optimal++}
    regret+=(g.optimal_value_num-g.action_value_nums[a.action])/g.mass;
  }
  if(result.legal)result.mean_regret_on_legal=regret/result.legal;
  return result
}

function trainingExample(p){
  const g=p.gold,table=Object.entries(g.action_value_nums).map(([a,v])=>a+": "+v+"/"+g.mass).join("; ");
  return {id:p.public.id,root:p.public.root,family:p.public.family,source:"LDT-COMP-11 exact synthetic oracle",messages:[{role:"user",content:JSON.stringify(p.public)},{role:"assistant",content:JSON.stringify({action:g.action,explanation:"There are "+g.mass+" compatible equiprobable assignments. Expected values of each first action followed by optimal continuation, with probe costs subtracted: "+table+". The maximum is "+g.optimal_value_num+"/"+g.mass+". Choose "+g.action+"."})}],oracle_certificate:g,provenance:"exact finite arithmetic; explanation summarizes oracle values, not an independently checked proof"}
}

const here=fileURLToPath(new URL('.',import.meta.url));
const blob=path=>{const b=readFileSync(resolve(here,path));return createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex')};
const sha=b=>createHash('sha256').update(b).digest('hex');
const [mode='verify',arg,filename]=process.argv.slice(2);
const result=ldt11();
if(mode==='verify'){
  const expected=JSON.parse(readFileSync(resolve(here,'receipt.json'),'utf8'));
  // Floating-point fit can differ slightly across runtime builds.
  function close(a,b){if(typeof a==='number'){assert.ok(typeof b==='number'&&Math.abs(a-b)<=1e-9*Math.max(1,Math.abs(b)));return}
    if(a&&typeof a==='object'){assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort());for(const k of Object.keys(a))close(a[k],b[k]);return}assert.equal(a,b)}
  close({...result.receipt,source_blob_sha:blob('budget_control.mjs')},expected);
  assert.equal(blob('upstream_ldt_comp.mjs'),'9145954e6635dcdfe259e56e5418263515748936');
  for(const rows of Object.values(result.packets)){const r=scoreActions(rows,rows.map(p=>({id:p.gold.id,action:p.gold.action})));assert.equal(r.optimal,rows.length);assert.equal(r.mean_regret_on_legal,0)}
  console.log(JSON.stringify({verified:true,packets:result.receipt.packet_counts}));
}else if(mode==='freeze'){
  if(!arg)throw Error('freeze requires destination');
  const out=resolve(arg),manifest={upstream_blob:blob('upstream_ldt_comp.mjs'),controller_blob:blob('budget_control.mjs'),files:{}};
  function emit(path,rows){const full=resolve(out,path);mkdirSync(resolve(full,'..'),{recursive:true});const text=rows.map(x=>JSON.stringify(x)).join('\n')+'\n';writeFileSync(full,text);manifest.files[path]={rows:rows.length,sha256:sha(text)}}
  const upstream=campaign();
  for(const [split,rows] of Object.entries(upstream.packets)){
    emit('public/ldt02_10/'+split+'.jsonl',rows.map(p=>p.public));emit('evaluator-only/ldt02_10/'+split+'.jsonl',rows.map(p=>p.gold));
  }
  for(const [split,rows] of Object.entries(result.packets)){
    emit('public/ldt11/'+split+'.jsonl',rows.map(p=>p.public));emit('evaluator-only/ldt11/'+split+'.jsonl',rows.map(p=>p.gold));
  }
  emit('training/ldt11.sft.jsonl',result.packets.train.map(trainingExample));
  emit('training/ldt02_10.answer_only.jsonl',upstream.packets.train.map(p=>({id:p.public.id,root:p.public.root,family:p.public.family,source:'EvalMath 02–10 exact oracle',messages:[{role:'user',content:JSON.stringify(p.public)},{role:'assistant',content:JSON.stringify({answer:p.gold.answer})}],provenance:'answer-only; no teacher reasoning trace'})));
  writeFileSync(resolve(out,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');console.log(JSON.stringify(manifest));
}else if(mode==='score'){
  if(!result.packets[arg]||!filename)throw Error('score requires train|dev|heldout and predictions.jsonl');
  const rows=readFileSync(filename,'utf8').split(/\r?\n/).filter(x=>x.trim()).map(JSON.parse);
  console.log(JSON.stringify(scoreActions(result.packets[arg],rows),null,2))
}else throw Error('verify | freeze DIR | score SPLIT FILE');
