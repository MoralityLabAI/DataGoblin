#!/usr/bin/env node
"use strict";
const fs=require("node:fs"),path=require("node:path");
function priority(path,kind,license,flags,bytes){
 const p=path.toLowerCase();
 const bulk=kind==="bulk_or_generated";
 const lane=/annotation_service|kb_(?:refseq|tf_binding|genomic|eqtl)|biogrid|taxonomy|reactome|uniprot|gene_annotation/.test(p)?"external_knowledge_graph":
 /(?:unigrams?|bigrams?|trigrams?|100k_sentences|gpt2-like)/.test(p)?"language_or_load_fixture":
 /(?:\/generated\/|\.generated\.metta$|_rules\.metta$)/.test(p)?"generated_symbolic_material":
 /(?:ilp|atp|chaining|abduc|induct|wmpln|\/pln|proof|inference.control|metamath|tptp)/.test(p)?"proof_and_inference":
 /(?:blend|generaliz|quantale|concept|hypothes|research_assistant)/.test(p)?"research_abstraction":
 /(?:attention|openpsi|planner|goal|decision|metamo|ecan|evidence|search)/.test(p)?"adaptive_control":
 /(?:chem|raf|reaction|bio_pln)/.test(p)?"scientific_symbolic":
 /(?:test|benchmark|fixture|examples)/.test(p)?"other_tests_examples":"other_source";
 const rights=["MIT","Apache-2.0"].includes(license)?"repository_permissive_component_review":"rights_quarantine";
 const review=bulk||flags.includes("dataset_and_generated_content_review")||lane==="external_knowledge_graph"||lane==="language_or_load_fixture"||lane==="generated_symbolic_material"?"bulk_component_review":"source_review";
 const rank=bytes===0?"empty":lane==="external_knowledge_graph"?"graph_substrate":lane==="language_or_load_fixture"?"low_taste_load_fixture":lane==="generated_symbolic_material"?"generated_review":(["proof_and_inference","research_abstraction","adaptive_control","scientific_symbolic"].includes(lane)?"reasoning_priority":"general_review");
 return {lane,rights,review,rank};
}
function indexReport(manifests){
 const groups={}, seen=new Map(), rows=[];
 for(const d of manifests){
  if(d.schema_version!=="metta-public-tree-inventory-v1"||d.source_admission!=="discovery_only"||d.tokenizer_count!==null)throw Error("bad inventory");
  const repo=d.repository;
  let count=0,bytes=0;
  for(const f of d.files){
   if(!/^[a-f0-9]{40}$/.test(f.git_blob_sha1)||!Number.isSafeInteger(f.bytes)||f.bytes<0||!f.path.endsWith(".metta")||!Array.isArray(f.review_flags))throw Error("bad file");
   if(seen.has(f.git_blob_sha1)&&seen.get(f.git_blob_sha1)!==f.bytes)throw Error("blob size mismatch");
   seen.set(f.git_blob_sha1,f.bytes); count++; bytes+=f.bytes;
   rows.push({repo,commit:d.commit,path:f.path,sha:f.git_blob_sha1,bytes:f.bytes,kind:f.kind_guess,license:d.license_spdx,flags:f.review_flags,...priority(f.path,f.kind_guess,d.license_spdx,f.review_flags,f.bytes),training_ready:false});
  }
  if(count!==d.summary.source_file_count||bytes!==d.summary.source_bytes)throw Error("inventory counts");
 }
 // Do not use a permissively labeled copy to launder an ambiguous source:
 // retain all aliases and all source-level rights flags in the output.
 for(const r of rows){let key=r.rank+"|"+r.rights;const g=groups[key]??={files:0,bytes:0};g.files++;g.bytes+=r.bytes;}
 return {schema:"dg-metta-research-priority-v1",training_ready:false,admitted_new_tokens:0,source_count:manifests.length,paths:rows.length,gross_bytes:rows.reduce((n,r)=>n+r.bytes,0),distinct_blobs:seen.size,dedup_bytes:[...seen.values()].reduce((a,b)=>a+b,0),groups,rows};
}
if(require.main===module){
 const [dir,out]=process.argv.slice(2);if(!dir||!out)throw Error("usage: node rank_discovery.cjs discovery_index NEW_output.json");
 const manifests=fs.readdirSync(dir).filter(f=>f.endsWith(".json")).sort().map(f=>JSON.parse(fs.readFileSync(path.join(dir,f),"utf8")));
 fs.writeFileSync(out,JSON.stringify(indexReport(manifests))+"\n",{flag:"wx"});
}
module.exports={priority,indexReport};
