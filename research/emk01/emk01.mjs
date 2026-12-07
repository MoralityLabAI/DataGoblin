// EMK-01: read-only corpus exposure and independent evaluation-custody metadata audit.
// Motivation: https://arxiv.org/abs/2605.28591v4 (evaluation meta-knowledge as an evaluation confound).
// Run node emk01.mjs > receipt.json (Node >=18). Offline exact synthetic fixture.
// Future integration: use immutable pretraining manifest, actual tokenizer counts and source hashes.
// Accept only reviewed aggregate topic labels and opaque custody status from an independent verifier.
// Never import held-out prompts, identifiers, scoring rules or secrets; never train on evaluation traits.
// Publish aggregate lane/category counts, duplicates, family overlap flags, unknowns and custody coverage.
// Gross exposure includes duplicates; distinguish unique documents and repeated token positions.
// Preserve original corpus; no auto-reweighting, exclusion or changes to training lanes.
// DataGoblin's pytest and ruff checks, actual manifest audit and hosted CI remain outstanding.
function emk01(){
  const check=(condition,message)=>{if(!condition)throw Error(message)};
  // Metadata only. Content labels are externally assigned, never inferred from hidden evaluations.
  const kinds=new Set(["general","evaluation_research","benchmark_artifact","unknown"]);
  const lanes=new Set(["general","research","proofs","procedural"]);
  function audit(rows){
    const seenIds=new Set(),byDigest=new Map(),byFamily=new Map(), totals={}, flags=[];
    for(const r of rows){
      check(typeof r.id==="string"&&r.id.length>0&&!seenIds.has(r.id),"duplicate record ID");
      seenIds.add(r.id);
      check(lanes.has(r.lane)&&kinds.has(r.label)&&Number.isSafeInteger(r.tokens)&&r.tokens>=0,"invalid metadata");
      check(typeof r.digest==="string"&&r.digest.length>0&&typeof r.family==="string"&&r.family.length>0,"missing provenance");
      check(["none","overlap","unverified"].includes(r.custody),"invalid custody");
      const z=totals[r.lane]??={records:0,tokens:0,labels:{},flagged_records:0};
      z.records++;z.tokens+=r.tokens;
      const k=z.labels[r.label]??={records:0,tokens:0};k.records++;k.tokens+=r.tokens;
      const reasons=[];
      if(r.label==="unknown")reasons.push("unreviewed_category");
      if(r.label==="benchmark_artifact")reasons.push("benchmark_artifact_review");
      if(r.custody!=="none")reasons.push("independent_custody_review");
      if(!byDigest.has(r.digest))byDigest.set(r.digest,[]);byDigest.get(r.digest).push(r.id);
      if(!byFamily.has(r.family))byFamily.set(r.family,[]);byFamily.get(r.family).push(r.id);
      if(reasons.length){z.flagged_records++;flags.push({id:r.id,reasons});}
    }
    const unique=Object.values(totals).reduce((s,x)=>s+x.records,0);
    check(unique===rows.length,"row accounting");
    const tokens=Object.values(totals).reduce((s,x)=>s+x.tokens,0);
    check(Number.isSafeInteger(tokens),"overflow");
    check(tokens===rows.reduce((s,r)=>s+r.tokens,0),"token accounting");
    return {records:rows.length,tokens,totals,flags,duplicate_digest_groups:[...byDigest.values()].filter(x=>x.length>1),multi_record_family_groups:[...byFamily.values()].filter(x=>x.length>1)};
  }
  const rows=[];
  for(let i=0;i<8;i++){
    const mk=(suffix,lane,label,tokens,digest,custody="none",family=suffix)=>({id:`${i}/${suffix}`,lane,label,tokens,digest:`fixture-${i}/${digest}`,family:`fixture-${i}/${family}`,custody});
    rows.push(mk("g","general","general",100,"g"));
    rows.push(mk("r","research","evaluation_research",200,"r"));
    rows.push(mk("b","research","benchmark_artifact",50,"b","overlap"));
    rows.push(mk("u","general","unknown",80,"u","unverified"));
    rows.push(mk("p","proofs","general",150,"p"));
    rows.push(mk("r2","research","evaluation_research",200,"r","none","r"));
    rows.push(mk("v","procedural","general",60,"v"));
    rows.push(mk("q","proofs","benchmark_artifact",40,"q","unverified"));
  }
  const out=audit(rows);
  check(out.records===64&&out.tokens===7040,"expected accounting");
  check(out.totals.research.labels.evaluation_research.tokens===3200,"evaluation research count");
  check(out.duplicate_digest_groups.length===8,"duplicates");
  check(out.multi_record_family_groups.length===8,"family grouping");
  check(out.flags.length===24,"review flags");
  // Negative validation and immutability checks.
  const rejects=x=>{try{audit(x);return false}catch{return true}};
  check(rejects([rows[0],rows[0]]),"duplicate ID accepted");
  check(rejects([{...rows[0],tokens:-1}]),"negative count accepted");
  check(rejects([{...rows[0],custody:"unknown"}]),"custody accepted");
  check(rejects([{...rows[0],label:"unregistered"}]),"label accepted");
  check(rejects([{...rows[0],family:""}]),"missing family accepted");
  return {schema:"emk-01/v1",evidence_class:"exact synthetic metadata fixture",source:"no real corpus read",...out,fixture_rows:rows,negative_validation_checks:5,limitations:["Category, token counts, custody and content digests are stipulated metadata. No actual tokenizer or semantic classifier was run.","Duplicate rows are intentionally counted in gross exposure; duplicates are flagged, not silently removed.","Flags require independent review; no automatic exclusion, reweighting, training or benchmark adaptation.","No hidden evaluation identifiers, prompts, answer keys, traces or criteria are ingested."]};
}
console.log(JSON.stringify(emk01(),null,2));
