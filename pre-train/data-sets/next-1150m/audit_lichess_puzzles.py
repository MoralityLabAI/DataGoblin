"""Replay official Lichess CC0 puzzles with legal chess transitions and exact source pointers."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import chess
import numpy as np
from audit_wholesale_sources import digest
from harvest_public_code import tokenizer
from replay_games_prior import Screen, need, sha, synthetic_prior
from replay_remaining_lanes import public_file

REPO = "Lichess/chess-puzzles"
REV = "eb829ef6086b084f3bf388deffc697e175059f72"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
MAX_POSITIONS = 24_000_000
CATEGORY_CAP = 4_000_000
MIN_RATING = 1300
COLS = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
        "Popularity", "NbPlays", "Themes"]
GAME_FIELDS = ("GameId", "GameUrl", "GameURL", "game_id", "game_url")
GAME_RE = re.compile(r"(?:https?://(?:www\.)?lichess\.org/)?([A-Za-z0-9]{8})(?:/(?:white|black))?(?:#\d+)?")
THEMES = ("mate", "endgame", "fork", "pin", "discoveredAttack", "deflection",
          "sacrifice", "other")


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def pins():
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(REPO, revision=REV, token=False)
    need(info.sha == REV, "source revision mismatch")
    card = info.card_data
    need(card is not None and card.get("license") == "cc0-1.0", "license metadata mismatch")
    result = []
    for f in api.list_repo_tree(REPO, path_in_repo="data", repo_type="dataset", revision=REV, token=False):
        if not re.fullmatch(r"data/train-\d+-of-\d+\.parquet", f.path):
            continue
        oid = getattr(getattr(f, "lfs", None), "sha256", None)
        need(isinstance(oid, str) and re.fullmatch("[0-9a-f]{64}", oid) is not None,
             "missing source file digest")
        result.append({"path": f.path, "sha256": oid, "bytes": f.size})
    result.sort(key=lambda m: m["path"])
    need(result, "no pinned parquet files")
    return result


def force_mate_two(board, first):
    """Check mate-in-one or mate-in-two witness over every legal defense."""
    b = board.copy(stack=False)
    b.push(first)
    if b.is_checkmate():
        return 1
    replies = list(b.legal_moves)
    if not replies:
        return None
    for reply in replies:
        b.push(reply)
        found = False
        for mate in list(b.legal_moves):
            b.push(mate)
            found |= b.is_checkmate()
            b.pop()
            if found:
                break
        b.pop()
        if not found:
            return None
    return 2


def game_identity(row):
    found = set()
    for key in GAME_FIELDS:
        value = row.get(key)
        match = GAME_RE.fullmatch(value.strip()) if isinstance(value, str) else None
        if match:
            found.add(match.group(1))
    return next(iter(found)) if len(found) == 1 else None


def parquet_batches(path):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    required = set(COLS)
    game_fields = [k for k in GAME_FIELDS if k in names]
    need(required <= names and bool(game_fields),
         "source schema mismatch; missing columns or game identity field")
    print(compact({"parquet": path.name, "game_identity_fields": game_fields}), flush=True)
    return parquet.iter_batches(batch_size=1024, columns=COLS+game_fields)


def project(row):
    if row["Rating"] < MIN_RATING or row["RatingDeviation"] > 150 or row["Popularity"] < 60 \
            or row["NbPlays"] < 10:
        return None, "quality_hold"
    moves = row["Moves"].split()
    if not 4 <= len(moves) <= 13:
        return None, "length_hold"
    themes = row["Themes"] or []
    try:
        b = chess.Board(row["FEN"])
        if not b.is_valid():
            return None, "invalid_board"
        setup = b.parse_uci(moves[0])
        b.push(setup)
        start = b.copy(stack=False)
        if b.is_game_over(claim_draw=False):
            return None, "terminal_start"
        states, san = [], []
        for uci in moves[1:]:
            move = b.parse_uci(uci)
            san.append(b.san(move))
            b.push(move)
            states.append(b.fen(en_passant="legal").split()[:4])
    except (ValueError, AssertionError):
        return None, "illegal_replay"
    category = next((k for k in THEMES[:-1] if k in themes), "other")
    if category == "mate" and not b.is_checkmate():
        return None, "mate_claim_hold"
    # Verify the provided mate-in-two move against all replies; reject the row
    # if this short forced-mate claim is not independently certified.
    certificate = None
    if "mateIn2" in themes:
        certificate = force_mate_two(start, start.parse_uci(moves[1]))
        if certificate != 2:
            return None, "mate2_certificate_hold"
    # Starting board identity excludes move counters and user/game metadata.
    start_key = " ".join(start.fen(en_passant="legal").split()[:4])
    game_id = game_identity(row)
    if not game_id:
        return None, "missing_game_id"
    root = "lichess-position:"+sha(start_key)
    game_root = sha(game_id)
    outcome = "checkmate" if b.is_checkmate() else "legal_nonterminal_line"
    answer = {"moves_san": san, "moves_uci": moves[1:],
              "final_fen": b.fen(en_passant="legal"), "line_outcome": outcome}
    if certificate:
        answer["forced_mate_within_moves"] = certificate
    text = ("Chess tactical exercise. Starting FEN: "+start.fen(en_passant="legal")
            +". Give the supplied tactical continuation as a legal move line, including replies, "
            "and the final position. The line was selected by the Lichess puzzle pipeline."
            "\nAnswer: "+compact(answer))
    proof = sha(compact({"start": start_key, "moves": moves[1:], "states": states,
                         "forced_mate_certificate": certificate}))
    return {"root": root, "game_root": game_root, "text": text, "source_sha256": sha(text),
            "verification_receipt_sha256": proof, "category": category,
            "rating": row["Rating"], "puzzle_id": row["PuzzleId"],
            "verification": "legal_replay_and_forced_mate2" if certificate else
                            "legal_replay_and_checkmate" if b.is_checkmate() else "legal_replay_upstream_tactic"}, None


def self_test():
    board = chess.Board()
    need(board.is_valid(), "initial board")
    # Fool's mate: after g4, Qh4 is an independently certified mate in one.
    for move in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(move)
    need(force_mate_two(board, board.parse_uci("d8h4")) == 1, "mate witness")
    need(game_identity({"GameId": "71ygsFeE/black#38"}) == "71ygsFeE", "game ID fixture")
    need(game_identity({"GameUrl": "https://lichess.org/71ygsFeE/black#38"}) == "71ygsFeE", "game URL fixture")
    need(game_identity({"GameUrl": "https://example.org/71ygsFeE"}) is None, "game domain fixture")
    print("PASS: chess forced-mate fixture")


def audit(indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    prior = synthetic_prior(indexes, tok)
    screen = Screen(prior)
    source_pins = pins()
    (out/"source-pins.json").write_text(json.dumps({"repo": REPO, "revision": REV,
        "members": source_pins}, sort_keys=True, indent=2)+"\n")
    seen_games, categories, counts = set(), Counter(), Counter()
    reports = []
    idx = out/"selected-rows.jsonl.gz"
    plain = hashlib.sha256()
    with idx.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        for m in source_pins:
            if counts["selected_positions"] >= MAX_POSITIONS-512:
                break
            path = public_file(REPO, REV, m["path"], m["sha256"], m["bytes"])
            local = Counter()
            ordinal = 0
            for batch in parquet_batches(path):
                for row in batch.to_pylist():
                    rownum = ordinal
                    ordinal += 1
                    local["rows"] += 1
                    # Fixed content-hash sampling prevents raw file ordering from
                    # dominating the selection; scan up to 750K sampled rows total.
                    if int(sha(row["PuzzleId"])[:8], 16) % 5 != 0:
                        continue
                    if counts["sampled_rows"]+local["sampled_rows"] >= 750_000:
                        break
                    local["sampled_rows"] += 1
                    item, reason = project(row)
                    if reason:
                        local[reason] += 1
                        continue
                    cat, game = item["category"], item["game_root"]
                    if game in seen_games:
                        local["game_root_hold"] += 1
                        continue
                    text = item.pop("text")
                    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                    n = len(ids)
                    if not 64 <= n <= 1024 or categories[cat]+n > CATEGORY_CAP \
                            or counts["selected_positions"]+local["selected_positions"]+n > MAX_POSITIONS:
                        local["budget_or_length_hold"] += 1
                        continue
                    reason = screen.evaluate(item["root"], ids)
                    local[reason+"_positions"] += n
                    local[reason+"_rows"] += 1
                    if reason != "selected":
                        continue
                    seen_games.add(game)
                    categories[cat] += n
                    rec = {**item, "positions": n, "member": m["path"], "row": rownum,
                           "source_revision": REV, "rights": "CC0-1.0",
                           "rights_status": "pending_review", "lane": "games_verified_synthetic"}
                    line = (compact(rec)+"\n").encode()
                    plain.update(line)
                    f.write(line)
                if counts["sampled_rows"]+local["sampled_rows"] >= 750_000 \
                        or counts["selected_positions"]+local["selected_positions"] >= MAX_POSITIONS-512:
                    break
            counts.update(local)
            reports.append({"member": m["path"], **dict(local)})
            print(compact(reports[-1]), flush=True)
            if counts["sampled_rows"] >= 750_000:
                break
    need(counts["selected_rows"] == len(seen_games) > 0, "game root accounting")
    need(idx.stat().st_size <= 100*1024*1024, "compressed index too large")
    result = {"schema": "aleph.lichess-puzzles.v1", "source": REPO, "revision": REV,
              "tokenizer_sha256": TOKENIZER_SHA, "source_pins_sha256": digest(out/"source-pins.json"),
              "index_sha256": plain.hexdigest(), "compressed_sha256": digest(idx),
              "counts": dict(counts), "category_positions": dict(categories), "members": reports,
              "prior_synthetic": prior[3], "admitted_positions": 0, "training_ready": False,
              "boundary": "Legal transition replay; checkmate verified when claimed; mate-in-two "
              "first move verified against all replies. Other tactical optimality is upstream only. "
              "Historical chess roots and private evaluation dedup pending."}
    (out/"receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


def replay(index, out, max_documents):
    from collections import defaultdict

    from collect_candidates import PartWriter

    r = json.loads((index/"receipt.json").read_text())
    p = json.loads((index/"source-pins.json").read_text())
    idx = index/"selected-rows.jsonl.gz"
    if not idx.is_file():
        # The workflow persists byte-exact pieces to stay within the repository file cap.
        parts = sorted(index.glob("selected-rows.jsonl.gz.part-*"))
        need(bool(parts), "missing compressed index or shards")
        import tempfile

        with tempfile.TemporaryDirectory(prefix="lichess-index-") as td:
            staged = Path(td)
            for name in ("receipt.json", "source-pins.json"):
                (staged/name).write_bytes((index/name).read_bytes())
            with (staged/idx.name).open("wb") as f:
                for part in parts:
                    f.write(part.read_bytes())
            return replay(staged, out, max_documents)
    need(digest(idx) == r["compressed_sha256"] and digest(index/"source-pins.json") == r["source_pins_sha256"]
         and p["repo"] == REPO and p["revision"] == REV, "manifest mismatch")
    grouped = defaultdict(dict)
    totals, h, seen = Counter(), hashlib.sha256(), set()
    with gzip.open(idx, "rb") as f:
        for line in f:
            h.update(line)
            rec = json.loads(line)
            need(rec["root"] not in seen, "duplicate root")
            seen.add(rec["root"])
            totals["rows"] += 1
            totals["positions"] += rec["positions"]
            if max_documents is None or totals["rows"] <= max_documents:
                grouped[rec["member"]][rec["row"]] = rec
    need(h.hexdigest() == r["index_sha256"] and totals["rows"] == r["counts"]["selected_rows"]
         and totals["positions"] == r["counts"]["selected_positions"], "index accounting mismatch")
    tok = tokenizer()
    out.mkdir(parents=True, exist_ok=False)
    writer = PartWriter(out)
    counts = Counter()
    for m in p["members"]:
        expected = grouped.pop(m["path"], {})
        if not expected:
            continue
        path = public_file(REPO, REV, m["path"], m["sha256"], m["bytes"])
        ordinal = 0
        for batch in parquet_batches(path):
            for row in batch.to_pylist():
                rec = expected.pop(ordinal, None)
                ordinal += 1
                if rec is None:
                    continue
                item, reason = project(row)
                need(reason is None and all(item[k] == rec[k] for k in (
                    "root", "game_root", "source_sha256", "verification_receipt_sha256",
                    "puzzle_id", "verification")), "replay identity mismatch")
                text = item["text"]
                n = len(tok.encode(text, add_special_tokens=False).ids)
                need(n == rec["positions"], "token count mismatch")
                writer.write({"root": rec["root"], "canonical_root": rec["root"], "doc_id": rec["root"],
                    "family": "lichess-"+rec["category"], "lane": "games_verified_synthetic",
                    "parent_lane": "open_reasoning", "objective": "next_token",
                    "view": "verified_game_trajectory", "verification": rec["verification"],
                    "verification_receipt_sha256": rec["verification_receipt_sha256"],
                    "source_repo": REPO, "source_uri": f"https://huggingface.co/datasets/{REPO}",
                    "source_revision": REV, "source_path": f"{m['path']}#row={rec['row']}",
                    "source_sha256": sha(text), "rights": "CC0-1.0", "rights_status": "pending_review",
                    "custody": "candidate", "train_designated": True, "game_root": rec["game_root"],
                    "text": text, "frozen_tokenizer_positions": n})
                counts["rows"] += 1
                counts["positions"] += n
            if not expected:
                break
        need(not expected, "missing source row")
    need(not grouped and counts["rows"] == (min(max_documents, totals["rows"])
         if max_documents is not None else totals["rows"]), "incomplete replay")
    writer.close()
    result = {"schema": "aleph.lichess-replay.v1", "counts": dict(counts),
              "manifest_sha256": r["index_sha256"], "max_documents": max_documents,
              "admitted_positions": 0, "training_ready": False}
    (out/"COMPLETE.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("self-test", "audit", "replay"))
    p.add_argument("--indexes", type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--max-documents", type=int)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "audit":
        audit(a.indexes, a.out)
    else:
        replay(a.index, a.out, a.max_documents)
