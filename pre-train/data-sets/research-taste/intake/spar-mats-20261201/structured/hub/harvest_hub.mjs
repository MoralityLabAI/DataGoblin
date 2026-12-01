#!/usr/bin/env node
// Offline candidate-only harvester for an explicitly downloaded pinned Codenames snapshot.
// Does not fetch data, execute source code, or admit tokens.
import {createHash} from "node:crypto";
import {readFileSync, readdirSync, lstatSync, mkdirSync, writeFileSync, openSync, writeSync, closeSync} from "node:fs";
import {resolve, join, dirname} from "node:path";
import {fileURLToPath} from "node:url";
import {splitGames,replayText} from "../pilot2/replay_codenames.mjs";

const REV = "982b61c249bbbb963c944acabcbf63c05bde4622";
const SOURCE = "mariiakoroliuk/codenames-AI";
const HOME = dirname(fileURLToPath(import.meta.url));
const sha = value => createHash("sha256").update(value).digest("hex");
const canonicalWordRoot = board => sha(JSON.stringify(board.map(x=>x.word).sort()));

function baselineRows() {
  const rows=[];
  for(const pilot of ["pilot1","pilot2"]){
    const folder=join(HOME,"..",pilot);
    for(const name of readdirSync(folder).sort()){
      if(!name.endsWith(".candidates.jsonl"))continue;
      for(const line of readFileSync(join(folder,name),"utf8").split("\n")){
        if(line.trim())rows.push(JSON.parse(line));
      }
    }
  }
  if(rows.length!==75)throw Error("unexpected GitHub baseline size; audit revised baseline before running");
  return rows;
}
function main(args){
  if(args.length!==3 || args[2]!==REV)throw Error("Usage: node harvest_hub.mjs LOCAL_SNAPSHOT OUT_DIR "+REV);
  const snapshot=resolve(args[0]), out=resolve(args[1]);
  const dir=join(snapshot,"game_logs");
  const names=readdirSync(dir).filter(n=>/^game_log_[0-9_]+\.txt$/.test(n)).sort();
  if(names.length!==78)throw Error("expected 78 source logs; inspect snapshot custody before proceeding");
  const seen=new Set(baselineRows().map(x=>x.root_board_key));
  const baseline=seen.size;
  const rowsByBucket={};
  const report={schema:"dg-codenames-hub-harvest-v1",source:SOURCE,declared_revision:REV,revision_attestation:"operator supplies immutable snapshot; hashes all actual local bytes; does not independently authenticate remote contents",scope:"candidate game annotation; no raw debate or private metadata; rights and global root holdout pending",baseline_unique_board_roots:baseline,files:[],counts:{source_bytes:0,started_games:0,validated_games:0,duplicate_games:0,held_games:0,candidate_utf8_bytes:0},admitted_positions:0,training_ready:false};
  mkdirSync(out,{recursive:false});
  const fd=openSync(join(out,"codenames-hub.candidates.jsonl"),"wx");
  try{
    for(const name of names){
      const path=join(dir,name);
      // HF snapshots can use symlinks into the local cache. Only read plain files
      // from an explicitly materialized local_dir; never follow arbitrary links.
      if(!lstatSync(path).isFile())throw Error("materialize plain local file: "+name);
      const buf=readFileSync(path);
      const digest=sha(buf);
      const text=new TextDecoder("utf-8",{fatal:true}).decode(buf);
      const games=splitGames(text);
      const entry={path:"game_logs/"+name,sha256:digest,bytes:buf.length,started_games:games.length,validated_games:0,duplicate_games:0,held_games:0,held_reasons:{}};
      report.counts.source_bytes+=buf.length;
      report.counts.started_games+=games.length;
      for(const g of games){
        let v;
        try{v=replayText(g.lines)}
        catch(e){entry.held_games++;const k=String(e.message).slice(0,150);entry.held_reasons[k]=(entry.held_reasons[k]??0)+1;continue}
        if(seen.has(v.canonical)){entry.duplicate_games++;continue}
        seen.add(v.canonical);
        const root=canonicalWordRoot(v.board);
        const bucket=parseInt(root.slice(0,8),16)%100;
        // Bucket is a proposed split within this source, never a global holdout certificate.
        const split=bucket<90?"candidate_train":bucket<95?"candidate_dev":"candidate_test";
        rowsByBucket[split]=(rowsByBucket[split]??0)+1;
        const row={id:"SM-CODE-HUB-"+sha(v.canonical).slice(0,24),kind:"annotated_codenames_replay_candidate",lane:"games",text:v.text,root_board_key:v.canonical,word_set_root_sha256:root,provisional_split:split,initial_team:v.initial_team,board:v.board,events:v.events,source:{dataset:SOURCE,revision:REV,path:entry.path,source_sha256:digest,line_start:g.start,line_end:g.end},license:{status:"pending_source_specific_and_upstream_rights",card_label:"Apache-2.0 in README prose; missing YAML"},validation:{status:"replay_pass",...v.stats},review:{status:"candidate_only_global_rights_and_holdout_pending",policy_training:false,raw_dialogue:false},utf8_bytes:Buffer.byteLength(v.text),accepted_tokens:0};
        writeSync(fd,JSON.stringify(row)+"\n");
        entry.validated_games++;
        report.counts.candidate_utf8_bytes+=row.utf8_bytes;
      }
      for(const k of ["validated_games","duplicate_games","held_games"])report.counts[k]+=entry[k];
      report.files.push(entry);
      console.error(JSON.stringify(entry));
    }
  }finally{closeSync(fd)}
  if(report.counts.started_games!==report.counts.validated_games+report.counts.duplicate_games+report.counts.held_games)throw Error("game accounting mismatch");
  report.provisional_split_counts=rowsByBucket;
  writeFileSync(join(out,"receipt.json"),JSON.stringify(report,null,2)+"\n",{flag:"wx"});
  console.log(JSON.stringify(report.counts,null,2));
}
main(process.argv.slice(2));
