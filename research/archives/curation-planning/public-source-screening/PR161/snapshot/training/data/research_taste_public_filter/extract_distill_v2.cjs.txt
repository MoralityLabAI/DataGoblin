#!/usr/bin/env node
"use strict";
const fs=require("node:fs"),crypto=require("node:crypto"),cp=require("node:child_process");
function extract(s){const a=s.match(/<(d-article|dt-article)(?:\s[^>]*)?>([\s\S]*?)<\/\1>/i);if(!a)throw Error("article absent");const off=a.index+a[0].indexOf(a[2]);const b=a[2].replace(/<!--[\s\S]*?-->|<(script|style|svg|iframe|figure|d-footnote|dt-footnote|pre)\b[^>]*>[\s\S]*?<\/\1>/gi,m=>" ".repeat(m.length));const starts=[...b.matchAll(/<(p|li|h[1-4])(?:\s[^>]*)?>/gi)];let groups=[],g={heading:"(introduction)",blocks:[]},skipped=0;function flush(){if(g.blocks.length)groups.push(g)}for(let i=0;i<starts.length;i++){let m=starts[i],st=m.index+m[0].length,lim=starts[i+1]?.index??b.length;let fragment=b.slice(st,lim);let end=fragment.search(new RegExp("</"+m[1]+"\\s*>","i"));if(end>=0)fragment=fragment.slice(0,end);let t=fragment.replace(/<[^>]+>/g," ").replace(/&(?:nbsp|amp|lt|gt|quot|#39);/g,x=>({"&nbsp;":" ","&amp;":"&","&lt;":"<","&gt;":">","&quot;":'"',"&#39;":"'"}[x])).replace(/\s+/g," ").trim();let words=t?t.split(/\s+/).length:0;if(m[1].startsWith("h")){if(t.length>220){skipped++;continue;}flush();g={heading:t,blocks:[]}}else if(words>=12){g.blocks.push({text:t,words,span:[off+m.index,off+st+fragment.length]});}}flush();return {groups,skipped}}
function main(){
 const [manifestFile,checkoutFile,out]=process.argv.slice(2);
 if(!manifestFile||!checkoutFile||!out)throw Error("usage: node extract_distill_v2.cjs manifest.json checkouts.json NEW_output.jsonl");
 const manifest=JSON.parse(fs.readFileSync(manifestFile,"utf8")),checkouts=JSON.parse(fs.readFileSync(checkoutFile,"utf8"));
 if(manifest.schema!=="dg-distill-section-curation-v2")throw Error("wrong manifest");
 const seen=new Set(),records=[];let uniqueWords=0,priorityWords=0;
 for(const d of manifest.docs){
  if(typeof checkouts[d.repo]!=="string")throw Error("missing local checkout "+d.repo);
  if(!/^[0-9a-f]{40}$/.test(d.revision)||!/^[0-9a-f]{40}$/.test(d.blob_sha))throw Error("invalid git identity");
  if(d.path.startsWith("/")||d.path.includes("..")||d.path.includes(":"))throw Error("bad path");
  const raw=cp.execFileSync("git",["-C",checkouts[d.repo],"show",d.revision+":"+d.path],{maxBuffer:32*1024*1024});
  const blob=crypto.createHash("sha1").update("blob "+raw.length+"\0").update(raw).digest("hex");
  if(blob!==d.blob_sha)throw Error("blob mismatch");
  const x=extract(raw.toString("utf8"));
  if(x.groups.length!==d.sections.length||x.skipped!==d.skipped_oversize_heading)throw Error("section mismatch");
  for(const [i,g] of x.groups.entries()){
   const ann=d.sections[i];if(ann.index!==i||ann.heading!==g.heading||ann.blocks.length!==g.blocks.length)throw Error("annotation mismatch");
   for(const [j,b] of g.blocks.entries()){
    const a=ann.blocks[j];if(a.words!==b.words||JSON.stringify(a.span)!==JSON.stringify(b.span))throw Error("span mismatch");
    const norm=b.text.normalize("NFKC").toLowerCase().replace(/\s+/g," ");
    const duplicate=seen.has(norm);seen.add(norm);if(duplicate!==a.exact_duplicate)throw Error("dedup mismatch");
    if(duplicate)continue;
    uniqueWords+=b.words;const priority=ann.tier==="S"||ann.tier==="A";if(priority)priorityWords+=b.words;
    records.push({schema:"dg-distill-candidate-passage-v2",canonical_root:d.repo+"@"+d.revision,source_uri:d.canonical_url,source_repo:d.repo,source_revision:d.revision,source_blob_sha:blob,source_path:d.path,source_span_utf16:b.span,section_index:i,section_heading:g.heading,block_index:j,review_priority:ann.tier,annotation_reason:ann.reason,word_count:b.words,priority_queue:priority,text:b.text,rights_status:d.rights_status,training_ready:false,assigned_split:null});
   }
  }
 }
 if(priorityWords!==manifest.stats.priority_unique_words)throw Error("priority count mismatch");
 fs.writeFileSync(out,records.map(r=>JSON.stringify(r)).join("\n")+"\n",{flag:"wx"});
 console.log(JSON.stringify({records:records.length,uniqueWords,priorityWords,training_ready:false},null,2));
}
if(require.main===module)main();
module.exports={extract};
