'use strict';
function nearTriage(rows,buckets,union){
 let saturated=0,nearPairs=0;const overfull=new Set(),near=[];
 for(const indices of buckets.values())if(indices.length>96){saturated++;for(const i of indices)overfull.add(i)}
 for(let i=0;i<rows.length;i++){
  const counts=new Map();
  for(const h of rows[i].signature){const indices=buckets.get(h)||[];if(indices.length>96)continue;for(const j of indices){if(j<=i||rows[i].normalized_sha256===rows[j].normalized_sha256)continue;counts.set(j,(counts.get(j)||0)+1)}}
  for(const [j,count] of counts){if(count<4)continue;const denom=Math.min(rows[i].signature.length,rows[j].signature.length);if(denom&&count/denom>=0.5){if(!rows[i].flags.includes("near_duplicate_candidate"))rows[i].flags.push("near_duplicate_candidate");if(!rows[j].flags.includes("near_duplicate_candidate"))rows[j].flags.push("near_duplicate_candidate");union(i,j);nearPairs++;if(near.length<10000)near.push({a:rows[i].path,b:rows[j].path,shared_bottom_shingles:count,signature_overlap:count/denom});}}
 }
 for(const i of overfull)rows[i].flags.push("saturated_similarity_bucket_review");
 return {saturated,nearPairs,overfull,near};
}
function makeScanner(digest){
  const allowed=new Set(["md","tex","rst"]),excluded=new Set(["vendor","thirdparty","references",".git","private","secrets"]);
  const idPattern=/^[A-Za-z0-9][A-Za-z0-9_.-]*$/;
  function eligible(path,size){const parts=path.split("/");return ["research","experiments","drafts"].includes(parts[0])&&!parts.some(x=>excluded.has(x.toLowerCase()))&&allowed.has(path.split(".").pop().toLowerCase())&&size>=301&&size<=250000;}
  function parse(s){
    const f=s.match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/);
    if(!f)return {body:s,meta:{},errors:s.startsWith("---\n")?["unterminated_frontmatter"]:[]};
    const fields=new Set(["id","kind","target","requires","refuted_by","invalidates"]);const meta={},errors=[];let key=null;
    const scalar=v=>{v=v.trim();if((v.startsWith('"')&&v.endsWith('"'))||(v.startsWith("'")&&v.endsWith("'")))v=v.slice(1,-1);return idPattern.test(v)?v:null};
    for(const line of f[1].split(/\r?\n/)){
      if(!line.trim()||line.trimStart().startsWith("#"))continue;
      const field=line.match(/^([A-Za-z_][\w-]*):\s*(.*)$/);
      if(field){key=fields.has(field[1])?field[1]:null;if(!key)continue;
        if(Object.hasOwn(meta,key)){errors.push("duplicate_"+key);continue;}
        let value=field[2].trim();let arr=value===""?[]:value.startsWith("[")&&value.endsWith("]")?(value.slice(1,-1).trim()?value.slice(1,-1).split(","):[]):[value];
        meta[key]=arr.map(scalar);if(meta[key].includes(null))errors.push("unsupported_"+key);
      }else if(key){const item=line.match(/^\s+-\s+(.+)$/);if(item){const v=scalar(item[1]);if(!v)errors.push("unsupported_"+key);else meta[key].push(v);}else errors.push("unsupported_"+key);}
    }
    for(const k of ["id","kind","target"])if(meta[k]&&meta[k].length!==1)errors.push("bad_cardinality_"+k);
    if(!meta.id?.[0]||!meta.kind?.[0])errors.push("missing_id_or_kind");
    return {body:s.slice(f[0].length),meta,errors};
  }
  function normalize(s){return s.normalize("NFC").replace(/\r\n?/g,"\n").split("\n").map(x=>x.replace(/[ \t]+$/,"")).join("\n").trim();}
  function hash32(s){let h=2166136261;for(let i=0;i<s.length;i++){h=Math.imul(h^s.charCodeAt(i),16777619)}return h>>>0;}
  function signature(s){const a=s.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[];if(a.length<12)return [];const values=new Set();for(let i=0;i+4<=a.length;i++)values.add(hash32(a.slice(i,i+4).join(" ")));return [...values].sort((a,b)=>a-b).slice(0,24);}
  function analyze(input){
    const {path,sha,bytes,text}=input,parsed=parse(text),body=normalize(parsed.body),m=parsed.meta;
    const holds=["rights_pending","privacy_review_pending","semantic_review_pending","exact_tokenization_pending","global_dedup_pending"];
    const flags=[];
    if(parsed.errors.length)flags.push(...parsed.errors);
    if(!m.id?.[0])flags.push("non_graph_prose_or_missing_id");
    if(/(?:^|\s)(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})(?:\b|$)|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:api[_ -]?key|password|secret|access[_ -]?token)\s*[:=]\s*["']?[A-Za-z0-9_./+=-]{12,}/i.test(text))flags.push("credential_pattern");
    if(/\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/i.test(text))flags.push("email_pattern");
    if(/(?:https?:\/\/(?:arxiv\.org|doi\.org)|\barXiv:\s*\d{4}\.\d{4,5}|\bdoi:\s*10\.|^>\s+\S)/im.test(text))flags.push("citation_or_quotation_review");
    const leading=body.slice(0,1400);
    let source_status=m.refuted_by?.filter(Boolean).length?"source_refuted":/^\s*(?:\*\*)?REFUTED\b/im.test(leading)?"source_refuted":/^\s*(?:\*\*)?OPEN\b/im.test(leading)?"source_open":/\bunreviewed\b/i.test(leading)?"source_unreviewed":"source_unadjudicated";
    return {path,sha,source_bytes:bytes,normalized_sha256:digest(body),id:m.id?.[0]||null,kind:m.kind?.[0]||null,target:m.target?.[0]||null,requires:(m.requires||[]).filter(Boolean),refuted_by:(m.refuted_by||[]).filter(Boolean),invalidates:(m.invalidates||[]).filter(Boolean),source_status,flags:[...new Set(flags)].sort(),hold_reasons:holds,signature:signature(body),training_positions:0,exact_tokens:null};
  }
  function resolve(rows,baseline=new Set()){
    rows.sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0);
    const parent=rows.map((_,i)=>i),find=i=>{while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i]}return i},union=(a,b)=>{a=find(a);b=find(b);if(a!==b)parent[Math.max(a,b)]=Math.min(a,b)};
    const ids=new Map(),blob=new Map(),body=new Map(),buckets=new Map(),reverse=rows.map(()=>[]),blocked=new Set();
    for(let i=0;i<rows.length;i++){const r=rows[i];if(r.id){if(!ids.has(r.id))ids.set(r.id,[]);ids.get(r.id).push(i)}
      for(const [key,map,flag] of [[r.sha,blob,"duplicate_blob"],[r.normalized_sha256,body,"duplicate_normalized_body"]]){if(map.has(key)){union(i,map.get(key));r.flags.push(flag);rows[map.get(key)].flags.push(flag)}else map.set(key,i)}
      if(baseline.has(r.normalized_sha256))r.flags.push("baseline_normalized_duplicate");
      for(const h of r.signature){if(!buckets.has(h))buckets.set(h,[]);buckets.get(h).push(i);}
      if(r.source_status==="source_refuted"||r.source_status==="source_open"||r.source_status==="source_unreviewed"||r.flags.some(x=>x.startsWith("unsupported_")||x.startsWith("bad_cardinality")||x.startsWith("duplicate_")&&!["duplicate_blob","duplicate_normalized_body"].includes(x)||x==="unterminated_frontmatter"||x==="missing_id_or_kind"))blocked.add(i);
    }
    let unresolved=0,ambiguous=0,requiresEdges=0,familyEdges=0;
    for(let i=0;i<rows.length;i++){const r=rows[i];if(r.id&&ids.get(r.id).length>1){r.flags.push("ambiguous_node_id");blocked.add(i)}
      r.unresolved_refs=[];r.ambiguous_refs=[];
      if(r.kind==="route"&&!r.target){r.flags.push("route_missing_target");blocked.add(i)}
      for(const [kind,refs] of [["target",r.target?[r.target]:[]],["requires",r.requires],["refuted_by",r.refuted_by],["invalidates",r.invalidates]])for(const x of refs){
        const hits=ids.get(x)||[];if(hits.length===0){r.unresolved_refs.push({kind,id:x});unresolved++;blocked.add(i);continue}
        if(hits.length>1){r.ambiguous_refs.push({kind,id:x});ambiguous++;blocked.add(i);continue}
        const j=hits[0];
        if(kind==="requires"){requiresEdges++;reverse[j].push(i)}
        else{familyEdges++;union(i,j);if(kind==="target")reverse[j].push(i);if(kind==="invalidates"){rows[j].flags.push("explicitly_invalidated_by_source");blocked.add(j)}}
      }
    }
    const {saturated,nearPairs,overfull,near}=nearTriage(rows,buckets,union);
    // A blocked premise or target propagates a review hold, never a mathematical truth verdict.
    const todo=[...blocked];for(let k=0;k<todo.length;k++)for(const j of reverse[todo[k]])if(!blocked.has(j)){blocked.add(j);todo.push(j)}
    for(let i=0;i<rows.length;i++){const r=rows[i];if(blocked.has(i))r.flags.push("dependency_review_hold");r.family_id=rows[find(i)].path;r.flags=[...new Set(r.flags)].sort();delete r.signature;}
    return {rows,near_candidates:near,summary:{documents:rows.length,unique_blob_sha:blob.size,unique_normalized_body_sha256:body.size,distinct_ids:ids.size,requires_edges:requiresEdges,family_edges:familyEdges,unresolved_edges:unresolved,ambiguous_edges:ambiguous,dependency_review_holds:blocked.size,near_candidate_pairs:nearPairs,near_candidate_rows_written:near.length,saturated_similarity_buckets:saturated,saturated_similarity_documents:overfull.size,family_components:new Set(rows.map(r=>r.family_id)).size,source_bytes:rows.reduce((n,r)=>n+r.source_bytes,0),training_positions_added:0,exact_tokens:null,status:"review_metadata_only"}};
  }
  return {eligible,parse,normalize,signature,analyze,resolve};
}
function selfTest(makeScanner){
  const scanner=makeScanner(s=>"fixture:"+s);
  const fm=(id,kind,extra,body)=>"---\nrg: 2\nid: "+id+"\nkind: "+kind+"\n"+extra+"\n---\n"+body;
  const body="A long enough example has many distinct words so the normalized document fingerprint can be compared. This material is for fixture evaluation.";
  const fixture=[
   ["research/a.md","a",fm("a","claim","refuted_by: [counter]","REFUTED.\n"+body)],
   ["research/b.md","b",fm("b","route","target: a\nrequires:\n  - c",body)],
   ["research/c.md","c",fm("c","claim","requires: [missing]","OPEN.\nA separate example.")],
   ["research/counter.md","d",fm("counter","claim","invalidates:\n  - a","A counterexample.")],
   ["research/e.md","e",fm("e","route","target: b\nrequires: [c]",body+"  \n")],
   ["research/f.md","f",fm("f","route","target: {bad: form}","Another fixture.")],
   ["research/g.md","g",fm("same","claim","", "A fixture.")],
   ["research/h.md","h",fm("same","claim","", "Another text.")],
   ["research/i.md","i",fm("i","route","target: same","Ambiguous fixture.")],
   ["research/j.md","j","Contact test@example.invalid; api_key = abcdefghijklmnopqrstuvwxyz."],
   ["research/k.md","k",fm("k","claim","requires: [b]","A dependent claim.")]];
  const rows=fixture.map(([path,sha,text])=>scanner.analyze({path,sha,bytes:text.length,text}));
  const out=scanner.resolve(rows),by=new Map(out.rows.map(r=>[r.path,r]));
  const tests=[
   ["block_requires",by.get("research/b.md").requires[0]==="c"],
   ["inline_refuted_by",by.get("research/a.md").refuted_by[0]==="counter"],
   ["same_family",by.get("research/a.md").family_id===by.get("research/counter.md").family_id&&by.get("research/b.md").family_id===by.get("research/e.md").family_id],
   ["normalized_body_duplicate",by.get("research/e.md").flags.includes("duplicate_normalized_body")],
   ["dependency_transitive",by.get("research/k.md").flags.includes("dependency_review_hold")],
   ["unresolved_reference",by.get("research/c.md").unresolved_refs[0].id==="missing"],
   ["ambiguous_reference",by.get("research/i.md").ambiguous_refs[0].id==="same"],
   ["unsupported_form",by.get("research/f.md").flags.includes("unsupported_target")],
   ["privacy_flags",by.get("research/j.md").flags.includes("email_pattern")&&by.get("research/j.md").flags.includes("credential_pattern")],
   ["no_raw_text_or_signature",out.rows.every(r=>!Object.hasOwn(r,"text")&&!Object.hasOwn(r,"signature"))],
   ["prose_policy",scanner.eligible("research/x.md",301)&&!scanner.eligible("research/private/x.md",301)&&!scanner.eligible("research/x.lean",1000)],
   ["zero_release",out.rows.every(r=>r.training_positions===0&&r.exact_tokens===null)]];
  // Fixture digest is identity by design; production uses SHA-256. Do not export fixture rows.
  if(tests.some(x=>!x[1]))throw Error(JSON.stringify(tests));
  return {status:"PASS",checks:tests.map(x=>x[0]),summary:out.summary};
}

const fs=require("node:fs"),crypto=require("node:crypto"),cp=require("node:child_process"),path=require("node:path");
const digest=s=>crypto.createHash("sha256").update(s,"utf8").digest("hex");
async function main(){
 if(process.argv[2]==="--self-test"){console.log(JSON.stringify(selfTest(makeScanner),null,2));return;}
 const [repo,commit,outDir,baselineFile]=process.argv.slice(2);
 if(!repo||!/^[0-9a-f]{40}$/.test(commit||"")||!outDir)throw Error("usage: node scan-math-graph.js <local-source-repo> <40-hex-commit> <output-dir> [baseline-jsonl]");
 const git=(args)=>cp.execFileSync("git",["-C",repo,...args],{maxBuffer:128*1024*1024});
 const actual=git(["rev-parse",commit+"^{commit}"]).toString().trim();if(actual!==commit)throw Error("commit mismatch");
 const scanner=makeScanner(digest),entries=git(["ls-tree","-r","-l","-z",commit,"--","research","experiments","drafts"]).toString("utf8").split("\0").filter(Boolean);
 const rows=[],skips={},errors=[];
 const child=cp.spawn("git",["-C",repo,"cat-file","--batch"],{stdio:["pipe","pipe","inherit"]});
 const exitCode=new Promise((resolve,reject)=>{child.on("error",reject);child.on("close",resolve)});
 const iterator=child.stdout[Symbol.asyncIterator]();let buf=Buffer.alloc(0);
 async function fill(){const x=await iterator.next();if(x.done)throw Error("unexpected cat-file EOF");buf=Buffer.concat([buf,x.value]);}
 async function line(){while(buf.indexOf(10)<0)await fill();const n=buf.indexOf(10),s=buf.subarray(0,n).toString();buf=buf.subarray(n+1);return s;}
 async function take(n){while(buf.length<n)await fill();const b=buf.subarray(0,n);buf=buf.subarray(n);return b;}
 try{
 for(const e of entries){
  const m=e.match(/^(\d+) blob ([0-9a-f]{40})\s+(\d+)\t([\s\S]+)$/);if(!m){skips.non_regular=(skips.non_regular||0)+1;continue;}
  const [,mode,sha,len,p]=m,bytes=Number(len);
  if(!["100644","100755"].includes(mode)||!scanner.eligible(p,bytes)){skips.outside_policy=(skips.outside_policy||0)+1;continue;}
  child.stdin.write(sha+"\n");
  const hdr=await line(),expected=sha+" blob "+bytes;if(hdr!==expected)throw Error("blob header mismatch for "+p);
  const raw=await take(bytes),end=await take(1);if(end[0]!==10)throw Error("blob framing mismatch");
  const check=crypto.createHash("sha1").update("blob "+bytes+"\0").update(raw).digest("hex");if(check!==sha)throw Error("blob hash mismatch: "+p);
  let text;try{text=new TextDecoder("utf-8",{fatal:true}).decode(raw);}catch{errors.push({path:p,sha,reason:"invalid_utf8"});continue;}
  if(text.includes("\0")){errors.push({path:p,sha,reason:"embedded_nul"});continue;}
  if(text.startsWith("version https://git-lfs.github.com/spec/v1")){errors.push({path:p,sha,reason:"lfs_pointer"});continue;}
  rows.push(scanner.analyze({path:p,sha,bytes,text}));
 }
 child.stdin.end();if(await exitCode!==0)throw Error("git cat-file failed");
 }catch(e){child.kill();throw e;}
 const baseline=new Set();if(baselineFile){for(const line of fs.readFileSync(baselineFile,"utf8").split(/\r?\n/)){if(!line.trim())continue;const x=JSON.parse(line);if(!/^[0-9a-f]{64}$/.test(x.normalized_sha256||""))throw Error("baseline must use same NFC/line-trim normalized body SHA-256");baseline.add(x.normalized_sha256);}}
 const out=scanner.resolve(rows,baseline);
 fs.mkdirSync(outDir,{recursive:true});
 for(const [file,data] of [["inventory.jsonl",out.rows],["near-candidates.jsonl",out.near_candidates],["read-errors.jsonl",errors]]){
  const fd=fs.openSync(path.join(outDir,file),"w");try{for(const x of data)fs.writeSync(fd,JSON.stringify(x)+"\n");}finally{fs.closeSync(fd);}
 }
 const summary={...out.summary,source_ref:commit,tree_entries:entries.length,skips,read_errors:errors.length,baseline_hashes:baseline.size,normalization:"NFC; CRLF->LF; per-line trailing horizontal whitespace removed; outer whitespace trim; frontmatter removed if delimited",near_detection:"heuristic bottom-24 FNV32 word-4-gram signatures; skip buckets >96; >=4 shared and overlap >=0.5; first 10000 pairs written; family holds for all detected pairs; not semantic dedup",limitations:["narrow graph metadata subset; unsupported edge syntax held","heuristic credential/contact/citation patterns; no clearance","missing references outside selected paths held","all records remain held; no split assigned","baseline optional, exact normalized hash only; global semantic dedup and tokenization remain open"]};
 fs.writeFileSync(path.join(outDir,"summary.json"),JSON.stringify(summary,null,2)+"\n");console.log(JSON.stringify(summary,null,2));
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
