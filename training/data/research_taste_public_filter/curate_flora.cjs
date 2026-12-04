#!/usr/bin/env node
"use strict";
const fs=require("node:fs"),crypto=require("node:crypto");
function audit(raw) {
  function csv(s) {
    let rows=[],r=[],f="",q=false;s=s.replace(/^\uFEFF/,"");
    for(let i=0;i<s.length;i++){let c=s[i];if(q){if(c==='"'){if(s[i+1]==='"'){f+='"';i++;}else q=false;}else f+=c;}else if(c==='"'){if(f.length)throw Error("bad quote");q=true;}else if(c===","){r.push(f);f="";}else if(c==="\n"){r.push(f.replace(/\r$/,""));rows.push(r);r=[];f="";}else f+=c;}
    if(q)throw Error("unterminated quote");if(r.length||f){r.push(f);rows.push(r);}let h=rows.shift();if(!h||new Set(h).size!==h.length)throw Error("bad header");
    return rows.map(r=>{if(r.length!==h.length)throw Error("ragged csv");return Object.fromEntries(h.map((k,i)=>[k,r[i]]));});
  }
  const rows=csv(raw), norm=s=>(s||"").normalize("NFKC").trim().toLowerCase().replace(/\s+/g," "), present=s=>!!norm(s)&&!["na","nan","null"].includes(norm(s)), wc=s=>(s.match(/[\p{L}\p{N}]+(?:[-'][\p{L}\p{N}]+)*/gu)||[]).length;
  const fields=["abstract_r","outcome_quote","outcome_replication_quote","outcome_computational_quote","outcome_robustness_quote"];
  const axes=[
    ["experimental_design",/\b(?:preregister\w*|pre-registered|randomi[sz]\w*|blind(?:ed|ing)?|control group|negative control|matched (?:sample|group|condition)|power analysis|sample size|experimental design|replicat\w* (?:the original|using|with|under|in a new)|protocol|manipulation check)\b/i],
    ["quantitative_evidence",/\b(?:confidence interval|credible interval|effect sizes?|standard error|bayes factor|meta.analy\w*|statistical power|statistically significant|non.significant|p\s*[<=>]\s*0?[.,]\d+|odds ratio|regression coefficient|equivalence test|prediction interval|correlation coefficient)\b/i],
    ["inference_limits",/\b(?:underpowered|confound\w*|bias|imprecis\w*|heterogene\w*|inconclusive|insufficient|limited (?:by|evidence|power)|cannot (?:exclude|distinguish|rule out|conclude)|does not (?:establish|imply|support)|not (?:possible|sufficient|enough) to|generalizability|generalisation|generalization|interpret\w* (?:with caution|cautiously)|uncertainty)\b/i],
    ["alternatives_and_robustness",/\b(?:robustness|sensitivity analys\w*|alternative (?:analys\w*|explanation|model|specification|hypothes\w*)|moderator|moderating|boundary condition|interaction effect|subgroup analys\w*|different (?:method|population|setting|condition|analys\w*)|conceptual replication|multiverse|specification curve|analytic choice)\b/i],
    ["failure_and_revision",/\b(?:fail(?:ed|ure|s)? to replicat\w*|did not replicat\w*|could not reproduc\w*|unable to reproduc\w*|not reproducible|inconsisten\w* (?:with|across|between)|contradict\w*|opposite (?:direction|effect)|discrepanc\w*|disconfirm\w*|did not support|not support\w* (?:the|our)|error in|missing (?:data|code)|coding error)\b/i],
    ["hypothesis_and_decision",/\b(?:hypothes\w*|predict\w* (?:that|whether)|test(?:ed|ing)? whether|distinguish between|rule out|examin\w* whether|investigat\w* whether|compare(?:d|s|ing)? (?:the|two|three|across|with)|research question|mechanism|causal inference)\b/i],
    ["research_economics",/\b(?:cost.effective|feasibility|resource constraint|limited resources|time consuming|computational cost|data availability|data access|sample efficiency|opportunity cost|power and precision|trade.off)\b/i]
  ];
  function score(t){let mask=0;axes.forEach((a,i)=>{if(a[1].test(t))mask|=1<<i;});let n=wc(t),c=axes.filter((a,i)=>mask&(1<<i)).length;let tier=n>=50&&(c>=4||((mask&1)&&(mask&2)&&(mask&28)))?"S":n>=25&&c>=2&&(mask&31)?"A":n>=12&&c>=1?"B":"C";return {tier,mask,n};}
  const rank=t=>"SABC".indexOf(t);
  const p=rows.map((_,i)=>i), find=i=>{while(p[i]!==i){p[i]=p[p[i]];i=p[i];}return i;}, union=(i,j)=>{i=find(i);j=find(j);if(i!==j)p[Math.max(i,j)]=Math.min(i,j);};
  const aliases=new Map(), exact=new Map(), ids=new Set(), entries=[];
  const link=(k,i)=>{if(aliases.has(k))union(i,aliases.get(k));else aliases.set(k,i);};
  const stat={rows:rows.length,replications:rows.filter(r=>r.type==="replication").length,reproductions:rows.filter(r=>r.type==="reproduction").length,rowTierCounts:{S:0,A:0,B:0,C:0},fieldTierCounts:{S:0,A:0,B:0,C:0},axisRowCounts:Object.fromEntries(axes.map(a=>[a[0],0])),fieldCounts:Object.fromEntries(fields.map(f=>[f,{present:0,words:0}])),missingOriginalDOI:0,missingRepeatDOI:0,missingEvidence:0};
  for(let i=0;i<rows.length;i++){
    let r=rows[i],id=(r.id||"").trim();if(!id||ids.has(id))throw Error("bad permanent id");ids.add(id);
    for(let side of ["o","r"]){let doi=norm(r["doi_"+side]).replace(/^https?:\/\/(?:dx\.)?doi\.org\//,"").replace(/^doi:\s*/,"");if(present(doi))link("doi:"+doi,i);else stat[side==="o"?"missingOriginalDOI":"missingRepeatDOI"]++;let title=norm(r["title_"+side]);if(title.length>=25&&present(r["year_"+side]))link("titleyear:"+title+"|"+r["year_"+side].trim(),i);}
    let e={i,id,flora_id:r.flora_id||"",tier:"C",mask:0,fs:[]};
    fields.forEach((k,j)=>{if(!present(r[k]))return;let g=score(r[k]),key=norm(r[k]);e.fs.push({j,key,g});e.mask|=g.mask;if(rank(g.tier)<rank(e.tier))e.tier=g.tier;stat.fieldTierCounts[g.tier]++;stat.fieldCounts[k].present++;stat.fieldCounts[k].words+=g.n;if(g.n>=40){if(exact.has(key))union(i,exact.get(key));else exact.set(key,i);}});
    if(!e.fs.length)stat.missingEvidence++;stat.rowTierCounts[e.tier]++;axes.forEach((a,j)=>{if(e.mask&(1<<j))stat.axisRowCounts[a[0]]++;});entries.push(e);
  }
  const comp=new Map(),sizes=new Map();for(const e of entries){let k=find(e.i);if(!comp.has(k)||e.id<comp.get(k))comp.set(k,e.id);sizes.set(k,(sizes.get(k)||0)+1);}
  stat.components=comp.size;stat.largestComponent=Math.max(0,...sizes.values());
  const ordered=entries.flatMap(e=>e.fs.map(f=>({e,f}))).sort((a,b)=>rank(a.f.g.tier)-rank(b.f.g.tier)||a.f.j-b.f.j||a.e.id.localeCompare(b.e.id)||a.f.key.localeCompare(b.f.key));
  const seen=new Set(), selected=new Set();
  stat.uniqueFields=0;stat.duplicateFields=0;stat.uniqueFieldWordsByTier={S:0,A:0,B:0,C:0};stat.selectedEmbeddedQuoteExclusions=0;stat.priorityWords=0;
  for(const {e,f} of ordered){if(seen.has(f.key)){stat.duplicateFields++;continue;}seen.add(f.key);stat.uniqueFields++;stat.uniqueFieldWordsByTier[f.g.tier]+=f.g.n;if(rank(f.g.tier)>1)continue;let ab=e.fs.find(x=>x.j===0);if(f.j!==0&&ab&&selected.has(e.i+"|0")&&f.g.n>=12&&ab.key.includes(f.key)){stat.selectedEmbeddedQuoteExclusions++;continue;}selected.add(e.i+"|"+f.j);stat.priorityWords+=f.g.n;}
  const records=entries.map(e=>[e.id,e.flora_id,comp.get(find(e.i)),e.tier,e.mask,e.fs.map(f=>[f.j,f.g.tier,f.g.mask,f.g.n,selected.has(e.i+"|"+f.j)?1:0])]);
  stat.priorityFields=selected.size;stat.priorityRows=records.filter(r=>r[5].some(f=>f[4])).length;
  return {schema:"dg-flora-research-taste-screen-v1",status:"review_priority_only",training_ready:false,admitted_new_tokens:0,axis_order:axes.map(a=>a[0]),field_order:fields,record_columns:["id","flora_id","component_min_record_id","review_priority","axis_bitmask","fields"],field_columns:["field_index","review_priority","axis_bitmask","word_count","priority_review_selected"],stats:stat,records,limitations:["Lexical priority heuristic, not calibrated semantic judgment; low tiers retained in index.","Exact normalized text deduplication, partial same-row quote containment; semantic/partial overlap and all previous exposures remain to audit.","DOI/title-year and substantial exact-text component links; additional publication lineage review required. No splits assigned.","Outcome codes not used in ranking. Quotes/abstracts are attributed retrospective evidence, not prospective inputs or independently verified truth.","Dataset license does not cover referenced publications; rights/attribution pending for individual components. No source prose or outcome labels published here.","Word counts are not Aleph token counts."]};
}
const input=process.argv[2],output=process.argv[3];if(!input||!output)throw Error("usage: node curate_flora.cjs pinned-flora.csv new-output.json");const b=fs.readFileSync(input);const hash=crypto.createHash("sha1").update("blob "+b.length+"\0").update(b).digest("hex");if(hash!=="2c08087605de40c08809c31ac468e7662c9d38da")throw Error("pinned Git blob mismatch");const r=audit(b.toString("utf8"));r.source={"repository":"forrtproject/flora-validation","revision":"f5a9e366994fa90aa1c73eff48f0813ecf4eb7c0","blob_sha":"2c08087605de40c08809c31ac468e7662c9d38da","path":"output/flora.csv","snapshot_date":"2026-11-29","release_note":"Working snapshot, distinct from the 2884-record November 23 Zenodo release.","url":"https://github.com/forrtproject/flora-validation/blob/f5a9e366994fa90aa1c73eff48f0813ecf4eb7c0/output/flora.csv"};fs.writeFileSync(output,JSON.stringify(r)+"\n",{flag:"wx"});console.log(JSON.stringify(r.stats,null,2));
