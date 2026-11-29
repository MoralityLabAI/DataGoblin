#!/usr/bin/env node
"use strict";
const fs=require("node:fs"),crypto=require("node:crypto"),cp=require("node:child_process");
function screen(text){
  // Lexical projection only. Strings/comments are skipped for head/variable/call counts.
  let depth=0,start=-1,head="",evalPrefix=false,pendingEval=-1,inString=false,escaped=false,inComment=false,atom="",atomDepth=0,atomStart=-1,formSymbols=0,variables=0,maxDepth=0,formHeads=new Set(),formTokens=[],tokenOverflow=false,forms=0,malformed=0,otherTop=0;
  const counts={},headCounts={},flags=new Set(),seen=new Set(),dup={count:0,chars:0},candidates=[];
  const assertNames=/^(?:assertEqualToResult|assertEqualMsg|assertEqual|assertTrue|assertFalse|assert|test)$/i;
  const effectNames=/^(?:import!|git-import!|include|load-file|import_prolog_function|py-atom|py-call|system|shell|exec|open-file|read-file|write-file|http-get|fetch|curl)$/i;
  const semanticNames=/^(?:check-type|match|unify|eval|superpose|collapse|case|let|let\*|if|foldl|foldr|map-atom|filter-atom|add-atom|remove-atom|new-space|bind!)$/i;
  const tally=(obj,k)=>obj[k]=(obj[k]||0)+1;
  function startForm(i){start=pendingEval>=0?pendingEval:i;evalPrefix=pendingEval>=0;pendingEval=-1;head="";formSymbols=0;variables=0;maxDepth=1;formHeads=new Set();formTokens=[];tokenOverflow=false;}
  function addToken(t,d){if(start<0)return;if(formTokens.length<32768)formTokens.push(t);else tokenOverflow=true;if(t==="("||t===")")return;formSymbols++;if(t.startsWith("$"))variables++;if(t.length<=128&&(effectNames.test(t)||semanticNames.test(t)||assertNames.test(t)))formHeads.add(t);if(d===1&&!head)head=t;}
  function flushAtom(){if(!atom)return;const t=atom,d=atomDepth,loc=atomStart;atom="";atomStart=-1;if(d===0){if(t==="!"){pendingEval=loc;return;}otherTop++;pendingEval=-1;return;}addToken(t,d);}
  function finish(end){
    const rawLen=end-start;const oversize=rawLen>32768||tokenOverflow;
    const hasEffect=[...formHeads].some(x=>effectNames.test(x));const hasReason=[...formHeads].some(x=>semanticNames.test(x));
    if(hasEffect)flags.add("external_or_effectful_symbol_present");
    if(oversize)flags.add("oversize_form");
    let kind=oversize?"oversize_form":evalPrefix?(hasEffect?"effectful_or_import_eval":assertNames.test(head)?"author_assertion":"other_eval"):head==="="?(variables>0?"variable_equation":"ground_equation"):head===":"?"type_or_typed_atom":"other_fact_or_form";
    forms++;tally(counts,kind);tally(headCounts,head||"(nested_or_empty)");
    const norm=oversize?null:JSON.stringify(formTokens);let duplicate=false;
    if(norm!==null){duplicate=seen.has(norm);if(duplicate){dup.count++;dup.chars+=rawLen;}else seen.add(norm);}
    if(!oversize&&!duplicate&&["author_assertion","variable_equation","other_eval"].includes(kind)&&!hasEffect&&candidates.length<2000){candidates.push({start_utf16:start,end_utf16:end,kind,head,variables,max_depth:maxDepth,symbols:formSymbols,reasoning_operator_present:hasReason,verification_status:"not_run",training_ready:false});}
    start=-1;pendingEval=-1;evalPrefix=false;depth=0;
  }
  for(let i=0;i<text.length;i++){const c=text[i];if(inComment){if(c==="\n")inComment=false;continue;}
    if(inString){atom+=c;if(escaped){escaped=false;continue;}if(c==="\\"){escaped=true;continue;}if(c==='"'){inString=false;flushAtom();}continue;}
    if(c===";"){flushAtom();inComment=true;continue;}
    if(c==='"'){flushAtom();atom=c;atomStart=i;atomDepth=depth;inString=true;continue;}
    if(c==="("){flushAtom();if(depth===0)startForm(i);else addToken("(",depth);depth++;maxDepth=Math.max(maxDepth,depth);continue;}
    if(c===")"){flushAtom();if(depth===0){malformed++;continue;}depth--;if(depth===0)finish(i+1);else addToken(")",depth);continue;}
    if(/\s/.test(c)){flushAtom();continue;}if(!atom){atomDepth=depth;atomStart=i;}atom+=c;
  }
  flushAtom();if(depth!==0||inString)malformed++;if(pendingEval>=0)malformed++;if(otherTop)flags.add("top_level_atom_or_non_sexpr_present");if(malformed)flags.add("unbalanced_or_incomplete_projection");
  return {utf16_chars:text.length,lines:text.split("\n").length,forms,counts,head_counts:Object.entries(headCounts).sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])).slice(0,12),exact_normalized_form_duplicates:dup,other_top_level_atoms:otherTop,malformed,flags:[...flags].sort(),candidate_spans:candidates,spans_capped:candidates.length===2000,training_ready:false};
}
function main(){
 const [indexPath,checkoutPath,out]=process.argv.slice(2);
 if(!indexPath||!checkoutPath||!out)throw Error("usage: node screen_research_sources.cjs ranked_index.json checkouts.json NEW_output.jsonl");
 const index=JSON.parse(fs.readFileSync(indexPath,"utf8")),checkouts=JSON.parse(fs.readFileSync(checkoutPath,"utf8"));
 if(index.schema!=="dg-metta-research-priority-v1")throw Error("wrong index");
 const seen=new Set(),fd=fs.openSync(out,"wx");
 let scanned=0,bytes=0,blocked=0;
 try{
 for(const r of index.rows){
  if(seen.has(r.sha))continue;seen.add(r.sha);
  const aliases=index.rows.filter(x=>x.sha===r.sha);
  const base={repo:r.repo,commit:r.commit,path:r.path,sha:r.sha,bytes:r.bytes,aliases:aliases.map(x=>({repo:x.repo,path:x.path,license:x.license,flags:x.flags,rank:x.rank})),training_ready:false,admitted_tokens:0};
  if(!/^[a-f0-9]{40}$/.test(r.sha)||!Number.isSafeInteger(r.bytes)||r.bytes<0)throw Error("bad blob identity");
  if(r.bytes===0||r.bytes>100000000){fs.writeSync(fd,JSON.stringify({...base,status:"size_review_only"})+"\n");blocked++;continue;}
  const chosen=aliases.find(x=>typeof checkouts[x.repo]==="string");
  if(!chosen){fs.writeSync(fd,JSON.stringify({...base,status:"missing_local_checkout"})+"\n");blocked++;continue;}
  let raw;try{raw=cp.execFileSync("git",["-C",checkouts[chosen.repo],"cat-file","blob",r.sha],{maxBuffer:r.bytes+1024});}catch(e){fs.writeSync(fd,JSON.stringify({...base,status:"missing_blob"})+"\n");blocked++;continue;}
  const sha=crypto.createHash("sha1").update("blob "+raw.length+"\0").update(raw).digest("hex");
  if(sha!==r.sha||raw.length!==r.bytes)throw Error("source hash/size mismatch");
  const text=new TextDecoder("utf-8",{fatal:true}).decode(raw);
  const annotation=screen(text);
  // Keep all aliases in custody. Parse/lexical observations are review hints;
  // even a ground equation could encode a derived dataset record.
  fs.writeSync(fd,JSON.stringify({...base,status:"review_only",annotation})+"\n");
  scanned++;bytes+=raw.length;
 }
 }finally{fs.closeSync(fd)}
 console.log(JSON.stringify({scanned,bytes,blocked,training_ready:false},null,2));
}
if(require.main===module)main();
module.exports={screen};
