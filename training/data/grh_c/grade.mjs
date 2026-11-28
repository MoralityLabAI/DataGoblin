import {readFileSync} from 'node:fs';
function grade(gold,predictions) {
  const canon=x=>x===null||typeof x!=="object"?JSON.stringify(x):Array.isArray(x)?"["+x.map(canon).join(",")+"]":"{"+Object.keys(x).sort().map(k=>JSON.stringify(k)+":"+canon(x[k])).join(",")+"}";
  const truth=new Map(gold.map(r=>[r.id,r]));
  if(truth.size!==gold.length)throw Error("duplicate gold id");
  const pred=new Map();
  for(const p of predictions){
    if(typeof p.id!=="string"||!truth.has(p.id)||pred.has(p.id)||!("answer" in p))throw Error("invalid, duplicate or unknown prediction");
    pred.set(p.id,p.answer);
  }
  const byFamily={};
  let correct=0,missing=0;
  for(const r of gold){
    const c=byFamily[r.family]??={correct:0,total:0,missing:0};
    c.total++;
    if(!pred.has(r.id)){missing++;c.missing++;continue;}
    if(canon(pred.get(r.id))===canon(r.answer)){correct++;c.correct++;}
  }
  return {correct,total:gold.length,missing,byFamily};
}
function publicPacket(r){return {id:r.id,family:r.family,task:r.task,input:r.input};}
const read=p=>readFileSync(p,'utf8').split(/\r?\n/).filter(Boolean).map(JSON.parse);
const [mode,gold,pred]=process.argv.slice(2);
if(mode==='public'&&gold){for(const r of read(gold))console.log(JSON.stringify(publicPacket(r)));}
else if(mode==='grade'&&gold&&pred)console.log(JSON.stringify(grade(read(gold),read(pred)),null,2));
else throw Error('Usage: node grade.mjs public GOLD.jsonl | node grade.mjs grade GOLD.jsonl PRED.jsonl');
