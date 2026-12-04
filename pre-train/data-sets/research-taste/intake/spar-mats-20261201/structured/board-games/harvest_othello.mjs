// Input: JSONL from separately hash-verified Parquet split; one {tokens:[...]} per row.
// Holdout is read first. Reject any training game sharing a 12-placement symmetry group.
// Output is candidate only; no raw model token IDs enter training text.
import {readFileSync,createReadStream,createWriteStream,mkdirSync} from "node:fs";
import {createInterface} from "node:readline";
import {createHash} from "node:crypto";
import {once} from "node:events";
import {join} from "node:path";
import {replay} from "./othello_replay.mjs";
const sha=s=>createHash("sha256").update(s).digest("hex");
const [test,train,out,attestation]=process.argv.slice(2);
if(!attestation||!out)throw Error("node harvest_othello.mjs TEST.jsonl TRAIN.jsonl NEW_OUTPUT_DIR SOURCE_ATTESTATION.json");
const meta=JSON.parse(readFileSync(attestation,"utf8"));
if(meta.revision!=="caafaff9fd273cd1783e146d039e262f97c9f5f8"||meta.dataset!=="adamkarvonen/othello_45MB_games"||meta.test_sha256!=="01c33df3286e232db2158f683ffd46d5fee33a83f128529a9dd9717d05815014"||meta.train_sha256!=="9488636e5fcc2528dd7606d965853825748857093d8dfbbec20d2cbaa0ff45a3")throw Error("source pin mismatch; verify actual Parquet SHA256 before converting");
mkdirSync(out,{recursive:false});
const held=new Set(),seen=new Set(),counts={test_rows:0,test_valid:0,test_invalid:0,train_rows:0,train_invalid:0,train_holdout_overlap:0,train_exact_duplicate:0,train_candidates:0,candidate_utf8_bytes:0,implicit_passes:0};
async function rows(path,fn){const rl=createInterface({input:createReadStream(path),crlfDelay:Infinity});let n=0;for await(const line of rl){n++;if(!line.trim())throw Error("empty input row "+n);await fn(JSON.parse(line),n)}}
await rows(test,async(row)=>{counts.test_rows++;try{let v=replay(row.tokens);held.add(v.group);counts.test_valid++}catch(e){counts.test_invalid++}});
if(counts.test_rows!==198125||counts.test_invalid!==0)throw Error("test coverage not verified; hold all");
const w=createWriteStream(join(out,"othello.candidates.jsonl"),{flags:"wx"});
await rows(train,async(row,n)=>{counts.train_rows++;let v;try{v=replay(row.tokens)}catch(e){counts.train_invalid++;return}if(held.has(v.group)){counts.train_holdout_overlap++;return}if(seen.has(v.root)){counts.train_exact_duplicate++;return}seen.add(v.root);const text="Othello verified replay. "+v.events.map(e=>(e.side===1?"B":"W")+":"+(e.kind==="pass"?"pass":e.square)).join(" ")+" | Final discs: black "+v.black+", white "+v.white+".";const record={id:"SM-OTHELLO-"+sha(v.root),kind:"legal_game_replay_candidate",lane:"games",text,game_root_sha256:sha(v.root),opening_group_sha256:sha(v.group),source:{dataset:meta.dataset,revision:meta.revision,split:"train",source_row:n,source_file_sha256:meta.train_sha256},validation:"legal full-board replay, automatic forced passes",review:{status:"candidate_only_rights_and_global_dedup_pending"},accepted_tokens:0};counts.train_candidates++;counts.candidate_utf8_bytes+=Buffer.byteLength(text);counts.implicit_passes+=v.passes;if(!w.write(JSON.stringify(record)+"\n"))await once(w,"drain")});w.end();await once(w,"finish");
if(counts.train_rows!==792498)throw Error("incomplete train input; do not use output");
if(counts.train_rows!==counts.train_invalid+counts.train_holdout_overlap+counts.train_exact_duplicate+counts.train_candidates)throw Error("row accounting mismatch");
const receipt={schema:"dg-othello-candidate-v1",source:meta,counts,test_groups:held.size,scope:"source split audit, exact move dedup and 12-placement symmetric prefix holdout; global holdout and rights remain pending; input attestation is operator-supplied",accepted_tokens:0,training_ready:false};
const {writeFileSync}=await import("node:fs");writeFileSync(join(out,"receipt.json"),JSON.stringify(receipt,null,2)+"\n",{flag:"wx"});console.log(JSON.stringify(receipt,null,2));
