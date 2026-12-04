"""Candidate-only chess extraction from pinned local archive or individual Parquet.

Requires python-chess, pyarrow (Parquet only), and the existing Aleph tokenizer.
No code from dataset is executed. All output is unadmitted; source rights and global
evaluation/corpus dedup must be reviewed before training.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, re, sqlite3, sys, zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "lichess_6gb": ("a2385563413d688d7e63cf0acbf6f77aeb281cb7a2ed1aac2bba8685f1fd78fc", "1a932e1abca935aae585f417ede39ecde4f2a620", "adamkarvonen/chess_games", "zip", "candidate"),
    "lichess_9gb": ("df2463a3cd0fdde441e7f6f52c3182ab1e404bbec65b107a6d850767946f0dd3", "1a932e1abca935aae585f417ede39ecde4f2a620", "adamkarvonen/chess_games", "zip", "candidate"),
    "individual_100mb": ("52af0a02722027003196e005d50005f686dc53a0763a2f98e142a05cd722d68b", "8bf5fcb7cdc46f60f55c00bdde4378d88d7906ac", "adamkarvonen/chess_sae_individual_games", "parquet", "source_probe_holdout"),
}
RESULTS={"1-0","0-1","1/2-1/2","*"}
def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def moves(text, minimum_plies=16):
    # Source uses compact SAN move numbers. Reject comments, headers, variations,
    # malformed and ambiguous moves instead of allowing a tolerant PGN parser
    # to silently discard them. Outcome strings are omitted from all training text.
    import chess
    if not isinstance(text,str) or len(text)>100_000:
        raise ValueError("bad transcript")
    text=text.strip().removeprefix(";").strip()
    if not text or ";" in text or any(x in text for x in ("{","}","[","]","(",")","$")):
        raise ValueError("not a single bare PGN")
    board=chess.Board()
    uci=[]; san=[]; ended=False; marker=None
    for word in text.split():
        if ended:
            raise ValueError("tokens after outcome")
        m=re.match(r"^(\d+)\.(\.\.)?",word)
        if m:
            if marker is not None or int(m[1])!=board.fullmove_number or bool(m[2])!= (board.turn==chess.BLACK):
                raise ValueError("move number mismatch")
            marker=m[0]; word=word[len(marker):]
            if not word: continue
        if word in RESULTS:
            if marker is not None: raise ValueError("dangling move number")
            ended=True; continue
        if board.is_game_over(claim_draw=False):
            raise ValueError("move after terminal")
        word=word.replace("0-0","O-O")
        mv=board.parse_san(word)
        actual=board.san(mv)
        if word!=actual:
            raise ValueError("noncanonical SAN")
        san.append(actual); uci.append(mv.uci()); board.push(mv); marker=None
    if marker is not None or len(uci)<minimum_plies:
        raise ValueError("short or dangling transcript")
    # Only the moves are verified, not historical game outcomes or source completeness.
    rendered=" ".join((f"{i//2+1}."+s if i%2==0 else s) for i,s in enumerate(san))
    # Include short prefix identities so legal short probe games are held without
    # making the source scan impossible. No move sequence is exposed by the hashes.
    prefixes = tuple(sha(" ".join(uci[:i])) for i in range(1, min(16,len(uci))+1))
    return rendered, sha(" ".join(uci)), prefixes[-1],len(uci),prefixes

def records(path,kind):
    if kind=="parquet":
        import pyarrow.parquet as pq
        f=pq.ParquetFile(path)
        if "text" not in f.schema_arrow.names: raise ValueError("missing text column")
        for batch in f.iter_batches(batch_size=2048,columns=["text"]):
            for row in batch.to_pylist(): yield row["text"]
    else:
        with zipfile.ZipFile(path) as z:
            names=[i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith(".csv")]
            if len(names)!=1: raise ValueError("archive must have one CSV; inspect manifest")
            info=names[0]
            if info.file_size>20_000_000_000: raise ValueError("archive uncompressed limit")
            with z.open(info) as f, io.TextIOWrapper(f,encoding="utf-8",errors="strict",newline="") as s:
                rd=csv.DictReader(s)
                if not rd.fieldnames or "transcript" not in rd.fieldnames: raise ValueError("missing transcript column")
                for row in rd: yield row["transcript"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",choices=PINS,required=True)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--max-rows",type=int,default=0,help="0: all rows; pilot first N rows is not representative")
    ap.add_argument("--max-tokens",type=int,default=0,help="0: unlimited candidate tokens")
    a=ap.parse_args()
    digest,rev,ds,fmt,role=PINS[a.source]
    if file_sha(a.input)!=digest: raise ValueError("pinned source SHA256 mismatch")
    if a.max_rows<0 or a.max_tokens<0: raise ValueError("negative limits")
    if role=="source_probe_holdout" and (a.max_rows or a.max_tokens):
        raise ValueError("source probe holdout must be scanned exhaustively")
    sys.path.insert(0,str(ROOT.parents[4]/"next-1150m"))
    from harvest_public_code import tokenizer
    tok=tokenizer() if role!="source_probe_holdout" else None
    if a.output.exists(): raise ValueError("output exists")
    a.output.mkdir(parents=True)
    con=sqlite3.connect(a.ledger)
    con.execute("CREATE TABLE IF NOT EXISTS flags(key TEXT PRIMARY KEY)")
    # Version the holdout flag and tables. Earlier ledgers cannot satisfy v2.
    con.execute("CREATE TABLE IF NOT EXISTS held_v2(prefix TEXT PRIMARY KEY, plies INTEGER NOT NULL)")
    con.execute("CREATE TABLE IF NOT EXISTS seen_v2(root TEXT PRIMARY KEY)")
    flag = "probe_scan_complete_v2:" + PINS["individual_100mb"][0]
    if role!="source_probe_holdout" and not con.execute("SELECT 1 FROM flags WHERE key=?",(flag,)).fetchone():
        raise ValueError("scan pinned individual probe set into ledger with v2 first")
    if role=="source_probe_holdout" and con.execute("SELECT 1 FROM seen_v2 LIMIT 1").fetchone():
        raise ValueError("probe scan must precede candidate output; use a fresh ledger")
    if role=="source_probe_holdout":
        import pyarrow.parquet as pq
        expected_probe_rows = pq.ParquetFile(a.input).metadata.num_rows
        if expected_probe_rows <= 0:
            raise ValueError("empty probe set")
    stats=Counter(); reached_eof=True
    with (a.output/"chess.candidates.jsonl").open("x",encoding="utf-8") as out:
        for n,raw in enumerate(records(a.input,fmt),1):
            if a.max_rows and n>a.max_rows: reached_eof=False;break
            stats["rows_read"]+=1
            try: text,root,prefix,nplies,prefixes=moves(raw, minimum_plies=1 if role=="source_probe_holdout" else 16)
            except ValueError:
                stats["parse_or_legal_hold"]+=1; continue
            stats["legal_transcripts"]+=1
            if role=="source_probe_holdout":
                con.execute("INSERT OR IGNORE INTO held_v2 VALUES (?,?)",(prefix,min(16,nplies)))
                stats["source_probe_holdout_rows"]+=1
                stats["short_probe_rows"]+=int(nplies<16)
                continue
            marks = ",".join("?" for _ in prefixes)
            if con.execute("SELECT 1 FROM held_v2 WHERE prefix IN ("+marks+") LIMIT 1",prefixes).fetchone():
                stats["source_probe_overlap"]+=1;continue
            if con.execute("SELECT 1 FROM seen_v2 WHERE root=?",(root,)).fetchone():
                stats["exact_duplicate"]+=1;continue
            positions=len(tok.encode(text,add_special_tokens=False).ids)
            if a.max_tokens and stats["candidate_positions"]+positions>a.max_tokens:
                stats["budget_hold"]+=1;reached_eof=False;break
            # Prefix group split protects overlapping openings within this intake.
            bucket=int(prefix[:8],16)%100
            split="candidate_train" if bucket<90 else "candidate_dev" if bucket<95 else "candidate_test"
            row={"id":"SM-CHESS-"+root,"kind":"legal_chess_transcript_candidate","lane":"games","text":text,"root_sha256":root,"prefix_group_sha256":prefix,"provisional_split":split,"plies":nplies,"source":{"dataset":ds,"revision":rev,"source_sha256":digest,"archive_family":a.source,"row":n},"candidate_positions":positions,"accepted_tokens":0,"review":"rights, full source and global overlap pending"}
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
            con.execute("INSERT INTO seen_v2 VALUES (?)",(root,))
            stats["candidate_rows"]+=1;stats["candidate_positions"]+=positions
            stats[split+"_positions"]+=positions
        if role=="source_probe_holdout" and reached_eof:
            # Any unparsed probe row can hide overlap. Fail closed.
            if stats["parse_or_legal_hold"] or stats["rows_read"]!=expected_probe_rows:
                raise ValueError("unresolved or incomplete probe rows; inspect before training scan")
            con.execute("INSERT OR IGNORE INTO flags VALUES (?)",(flag,))
        con.commit()
    con.close()
    receipt={"schema":"dg-chess-candidate-v2","source":a.source,"source_sha256":digest,"source_revision":rev,"source_role":role,"counts":dict(stats),"reached_eof":reached_eof,"tokenizer_sha256":"9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c","training_ready":False,"admitted_positions":0}
    (a.output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt,indent=2))
if __name__=="__main__": main()
