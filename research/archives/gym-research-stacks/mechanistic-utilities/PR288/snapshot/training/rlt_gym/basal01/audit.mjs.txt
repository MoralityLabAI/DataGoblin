// Independent receipt audit, using only the emitted records.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const runner = fileURLToPath(new URL("./run.mjs", import.meta.url));
function run(seed) {
  const p = spawnSync(process.execPath, [runner, "--rows", "--check", "--seed="+seed],
    {encoding:"utf8", maxBuffer:16*1024*1024});
  assert.equal(p.status,0,p.stderr);
  return JSON.parse(p.stdout);
}
function distance(edges,s,g) {
  const nodes = new Set([s,g,...edges.flat()]);
  const d = new Map([...nodes].map(n=>[n,Infinity]));
  d.set(s,0);
  // Independent Bellman-Ford relaxation, not the generator's BFS.
  for(let i=0;i<nodes.size;i++)
    for(const [a,b] of edges)d.set(b,Math.min(d.get(b),d.get(a)+1));
  return d.get(g);
}
function check(report) {
  assert.equal(report.schema,"basal01.receipt.v1");
  assert.equal(report.roots.length,224);
  assert.equal(report.examples.length,1792);
  const roots = new Map(report.roots.map(r=>[r.id,r]));
  assert.equal(roots.size,224);
  const groups = new Map();
  for(const row of report.examples){
    const {observation:o,target:t,certificate:c,family:f,root,split}=row;
    assert.equal(roots.get(root).split,split);
    const key=root+"/"+f;
    groups.set(key,[...(groups.get(key)||[]),row]);
    switch(f){
      case "B": {
        const truth=c.initial_bit;
        assert.equal(o.state.filter(v=>v!==truth).length,1);
        assert.notEqual(o.state[c.fault_index],truth);
        assert.deepEqual(t.state,[truth,truth,truth]);break;
      }
      case "C": case "F": {
        assert.equal(t.path[0],o.start);
        assert.equal(t.path.at(-1),o.goal);
        assert.equal(t.path.length-1,distance(o.edges,o.start,o.goal));
        assert.equal(c.optimal_edges,t.path.length-1);
        for(let i=1;i<t.path.length;i++)
          assert(o.edges.some(([a,b])=>a===t.path[i-1]&&b===t.path[i]));
        if(f==="C")assert(o.potential[t.path[1]]>o.potential[o.start]);
        break;
      }
      case "E": {
        assert.equal(row.label_kind,"simulator_latent_label");
        assert.deepEqual(o.observations.map(v=>v^t.latent_bit),c.noise);
        break;
      }
      case "G": {
        assert.equal(t.trace.length,o.steps+1);
        assert.equal(t.trace[0],o.start);
        assert.equal(t.trace.at(-1),t.answer);
        for(let i=1;i<t.trace.length;i++)assert.equal(t.trace[i],o.next[t.trace[i-1]]);
        assert.deepEqual(t.trace,c.chain_prefix);break;
      }
      case "H": {
        assert.equal(o.visible,0);
        assert.equal(t.future,o.latent[0]^o.query_mask);
        assert.equal(c.target_donor.filter((v,i)=>v!==o.latent[i]).length,1);
        assert.equal(c.sham_donor.filter((v,i)=>v!==o.latent[i]).length,1);
        assert.notEqual(c.target_donor[0]^o.query_mask,t.future);
        assert.equal(c.sham_donor[0]^o.query_mask,t.future);break;
      }
      default: throw Error("unexpected family "+f);
    }
  }
  for(const root of roots.keys()){
    for(const f of ["B","C","F","G"])assert.equal(groups.get(root+"/"+f).length,1);
    for(const f of ["E","H"]){
      const pair=groups.get(root+"/"+f);
      assert.equal(pair.length,2);
      if(f==="E"){
        assert.deepEqual(pair[0].certificate.noise,pair[1].certificate.noise);
        assert.notEqual(pair[0].target.latent_bit,pair[1].target.latent_bit);
      } else {
        assert.equal(pair[0].observation.visible,pair[1].observation.visible);
        assert.equal(pair[0].observation.query_mask,pair[1].observation.query_mask);
        assert.equal(pair[0].observation.latent[1],pair[1].observation.latent[1]);
        assert.notEqual(pair[0].target.future,pair[1].target.future);
      }
    }
  }
  for(const [split,n] of Object.entries({train:96,dev:64,public_eval:64})){
    const rs=report.roots.filter(r=>r.split===split);
    assert.equal(rs.length,n);
    assert.equal(report.splits[split].oracle_rows,n*8);
    for(const [f,metrics] of Object.entries(report.splits[split].metrics))
      for(const [k,v] of Object.entries(metrics))
        assert.equal(v,rs.reduce((sum,r)=>sum+r.metrics[f][k],0)/n);
  }
  assert.equal(report.D.triples,84);
  assert.equal(report.D.wins,8);
  assert.equal(report.D.transport_errors,0);
}
const a=run(20261204);
check(a);
assert.deepEqual(a,run(20261204));
const b=run(20261205);
check(b);
assert.notDeepEqual(a.roots,b.roots);
console.log("BASAL-01: two public seeds; 3584 oracle rows audited; exact replay passed.");
