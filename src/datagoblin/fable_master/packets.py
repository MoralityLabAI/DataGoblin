"""FABLE-MASTER-01: pinned native public packet preparation and request import."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "configs" / "fable_master_01" / "catalog.json"
MODEL = "claude-fable-5-2"
SCHEMA = "dg.fable_master01.v1"
SYSTEM = (
    "Complete the supplied public research task exactly as specified. "
    "Use checkable reasoning and the requested response format."
)
ACTIVE = {"distill", "cotp", "lsa", "pcb", "preview", "bundle", "program", "interactive"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def catalog():
    result = read(CATALOG)
    require(result["schema"] == "dg.fable_master01.catalog.v1", "catalog schema")
    rows = result["campaigns"]
    require(len({x["id"] for x in rows}) == len(rows), "campaign duplicate")
    require(len({x["gym_id"] for x in result["distill_gyms"]}) == 25, "Distill registry incomplete")
    for row in rows:
        require(re.fullmatch(r"[0-9a-f]{40}", row["commit"]) is not None, "commit pin")
        require(re.fullmatch(r"[0-9a-f]{40}", row["blob"]) is not None, "blob pin")
        require(row["custody"] == "research_only" and row["training_eligible"] is False, "custody")
    return result


def campaign(cid):
    found = [row for row in catalog()["campaigns"] if row["id"] == cid]
    require(len(found) == 1, "unknown or unresolved campaign: " + cid)
    return found[0]


def checked_checkout(path, entry):
    path = Path(path).resolve()
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    require(head == entry["commit"], "checkout does not match catalog commit for " + entry["id"])
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=all"], text=True
    ).strip()
    require(not dirty, "use an isolated clean pinned checkout")
    blob = subprocess.check_output(
        ["git", "-C", str(path), "hash-object", str(path / entry["path"])], text=True
    ).strip()
    require(blob == entry["blob"], "catalog source blob changed")
    return path


def offline(cwd, argv):
    # Trusted, specifically named repository entrypoints, never actor-supplied commands.
    allow = {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR", "TEMP", "TMP",
             "LANG", "LC_ALL", "VIRTUAL_ENV"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allow}
    env.update(PYTHONPATH=os.pathsep.join((str(cwd / "src"), str(cwd))),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                         encoding="utf-8", timeout=600, check=False)
    if run.returncode:
        raise RuntimeError("pinned preparation failed: " + run.stderr[-1500:])
    return run.stdout


def normalized(entry, row, effort, max_tokens):
    require(entry["adapter"] in ACTIVE, "archive/offline campaign cannot submit")
    require(effort in {"low", "medium", "high"}, "registered effort")
    require(type(max_tokens) is int and 128 <= max_tokens <= 64000, "bounded generation")
    native_id = row["custom_id"]
    require(isinstance(native_id, str) and 1 <= len(native_id) <= 256, "native request id")
    system, user = row["system"], row["user"]
    require(isinstance(system, str) and isinstance(user, str) and bool(user.strip()), "public prompt text")
    require(len((system + user).encode()) <= 512_000, "bounded public prompt")
    root = str(row.get("root_id", native_id))
    # Different output caps do not silently authorize resending the same request.
    key = digest([entry["id"], native_id, system, user])
    return {"id": "fm_" + key[:48], "native_id": native_id, "root_id": root,
            "campaign": entry["id"], "repository": entry["repository"], "commit": entry["commit"],
            "system": system, "user": user, "effort": effort, "max_tokens": max_tokens,
            "custody": "research_only", "training_eligible": False}


def make_bundle(cid, rows, *, effort="medium", max_tokens=16384):
    e = campaign(cid)
    jobs = [normalized(e, row, effort, max_tokens) for row in rows]
    require(bool(jobs), "empty request bundle")
    require(len({j["native_id"] for j in jobs}) == len(jobs), "duplicate native ID")
    return {"schema": SCHEMA, "campaign": cid, "jobs": jobs, "custody": "research_only",
            "training_eligible": False, "bundle_sha256": digest(jobs)}


def import_native(cid, path, *, effort="medium", max_tokens=16384):
    """Import native request bundle, actual PCB preview, or external public prompt.

    Operator must review the final immutable plan before generation. Importing
    a file does not prove it is public. No gold/host packet is auto-discovered.
    """
    e = campaign(cid)
    require(e["adapter"] in ACTIVE, "non-callable campaign")
    path = Path(path)
    if e["adapter"] in {"pcb", "preview"}:
        rows = []
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            params = item.get("params", item)
            require(params.get("model") == MODEL, "preview model mismatch")
            messages = params["messages"]
            require(len(messages) == 1 and messages[0]["role"] == "user", "preview turn contract")
            user = messages[0]["content"]
            require(isinstance(user, str), "preview content must be text")
            packet = json.loads(user)
            native = str(packet.get("id", packet.get("packet_id", f"preview-{i}")))
            rows.append({"custom_id": native, "root_id": native, "system": params["system"], "user": user})
    else:
        doc = read(path)
        if e["adapter"] == "program" and isinstance(doc, dict) and "prompt" in doc:
            require(doc.get("complete") is not True, "program already complete")
            prompt = doc["prompt"]
            native = "program_" + digest(prompt)[:32]
            rows = [{"custom_id": native, "root_id": native, "system": SYSTEM, "user": prompt}]
        else:
            require(isinstance(doc, dict) and isinstance(doc.get("requests"), list), "native requests bundle required")
            if "training_eligible" in doc:
                require(doc["training_eligible"] is False, "nonresearch native custody")
            if "custody" in doc:
                require(doc["custody"] in {"research_only", "reference_only"}, "nonresearch native custody")
            rows = doc["requests"]
    return make_bundle(cid, rows, effort=effort, max_tokens=max_tokens)


DISTILL_HELPER = r"""
import json
from pathlib import Path
from Distill.inky_free import load_plan
from Distill.core import render_prompt
import sys
_, packets = load_plan(Path(sys.argv[1]))
print(json.dumps([{"custom_id":p["packet_id"],"root_id":p["gym_id"],
                   "system":"Complete the registered research examination.",
                   "user":render_prompt(p)} for p in packets]))
"""
COTP_HELPER = r"""
import json, sys
from pathlib import Path
from datagoblin.training_gym.dg_cotp_02.frontier import load_frontier_roots
from datagoblin.training_gym.dg_cotp_02.fable_client import WAVE1_SYSTEM_PROMPT, build_wave1_user_prompt
roots = load_frontier_roots(Path("configs/dg_cotp_02/frontier_manifest.json"))
rows = [r for r in roots if r.split in {"discovery","development"} and r.oracle_excluded]
rows.sort(key=lambda r:r.root_id)
n = int(sys.argv[1])
if n:
    rows=rows[:n]
print(json.dumps([{"custom_id":"master-wave1__"+r.root_id,"root_id":r.root_id,
                   "system":WAVE1_SYSTEM_PROMPT,"user":build_wave1_user_prompt(r)} for r in rows]))
"""
LSA_FAMILIES = ("pointer", "modular", "xor", "horn", "dag_peak", "retention", "belief", "revocation")


def prepare(cid, checkout, out, *, profile="pilot", limit=0, seed=20261129,
            effort="medium", max_tokens=16384):
    e = campaign(cid)
    require(e["adapter"] in {"distill", "cotp", "lsa", "pcb"}, "use native import or interactive adapter")
    require(profile in {"pilot", "full"} and 0 <= limit <= 2048, "preparation scope")
    out = Path(out).resolve()
    cwd = checked_checkout(checkout, e)
    out.mkdir(parents=True, exist_ok=False)
    if e["adapter"] == "distill":
        native = out / "native_distill"
        argv = [sys.executable, "-m", "Distill.inky_free", "prepare", "--out", str(native),
                "--mode", "fixture", "--seed", str(seed), "--per-family", "1" if profile == "pilot" else "3",
                "--research-per-family", "1" if profile == "pilot" else "6"]
        argv += ["--include-design"] if profile == "pilot" else ["--design-mode", "full"]
        offline(cwd, argv)
        rows = json.loads(offline(cwd, [sys.executable, "-c", DISTILL_HELPER, str(native)]))
    elif e["adapter"] == "cotp":
        n = limit if limit else (12 if profile == "pilot" else 0)
        rows = json.loads(offline(cwd, [sys.executable, "-c", COTP_HELPER, str(n)]))
    elif e["adapter"] == "lsa":
        rows = []
        for i, family in enumerate(LSA_FAMILIES):
            dest = cwd / "runs" / "lsa_wr01" / ("master-" + digest([str(out), seed, family])[:20])
            offline(cwd, [sys.executable, "scripts/run_lsa_wr01.py", "prepare", "--family", family,
                          "--data-seed", str(seed+i), "--probe-seed", str(seed+100+i),
                          "--effort", effort, "--max-tokens", str(max_tokens), "--out", str(dest)])
            request = read(dest / "request.json")
            rows.extend(request["requests"])
            write(out / "native" / family / "request.json", request)
            write(out / "native" / family / "host.json", read(dest / "host.json"))
    else:
        native = out / "native_pcb"
        directory = cwd / "gyms" / "ProofCompactBench"
        offline(directory, ["node", "bench.mjs", "build-public", str(native)])
        packet = out / "train.trace.public.jsonl"
        offline(directory, ["node", "trace.mjs", "packets", str(native / "train.gold.jsonl"), str(packet)])
        preview = out / "preview"
        n = limit or (24 if profile == "pilot" else 384)
        offline(directory, ["node", "fable.mjs", "preview", str(packet), str(preview), "--limit", str(n),
                            "--effort", effort, "--max-tokens", str(max_tokens)])
        bundle = import_native(cid, preview / "requests.preview.jsonl", effort=effort, max_tokens=max_tokens)
        write(out / "bundle.json", bundle)
        return bundle
    if limit:
        rows = rows[:limit]
    bundle = make_bundle(cid, rows, effort=effort, max_tokens=max_tokens)
    write(out / "bundle.json", bundle)
    return bundle


def verify_job(j):
    e = campaign(j["campaign"])
    expected = normalized(e, {"custom_id": j["native_id"], "root_id": j["root_id"],
                               "system": j["system"], "user": j["user"]}, j["effort"], j["max_tokens"])
    require(j == expected, "request identity mismatch")


def make_plan(bundles):
    jobs = []
    for bundle in bundles:
        require(bundle["schema"] == SCHEMA and bundle["bundle_sha256"] == digest(bundle["jobs"]), "bundle digest")
        require(all(j["campaign"] == bundle["campaign"] for j in bundle["jobs"]), "bundle campaign mismatch")
        jobs.extend(bundle["jobs"])
    require(1 <= len(jobs) <= 1024, "bounded plan size; split larger rosters")
    for j in jobs:
        verify_job(j)
    require(len({j["id"] for j in jobs}) == len(jobs), "duplicate request")
    require(len({(j["campaign"], j["native_id"]) for j in jobs}) == len(jobs), "native result ID collision")
    plan = {"schema": SCHEMA, "model": MODEL, "catalog_sha256": digest(catalog()),
            "jobs": jobs, "custody": "research_only", "training_eligible": False}
    plan["plan_sha256"] = digest(plan)
    return plan


def verify_plan(plan):
    require(plan["schema"] == SCHEMA and plan["model"] == MODEL, "plan version")
    require(plan["catalog_sha256"] == digest(catalog()), "catalog changed")
    require(plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"}), "plan hash")
    require(plan["training_eligible"] is False and plan["custody"] == "research_only", "plan custody")
    require(1 <= len(plan["jobs"]) <= 1024 and len({j["id"] for j in plan["jobs"]}) == len(plan["jobs"]), "plan IDs")
    require(len({(j["campaign"], j["native_id"]) for j in plan["jobs"]}) == len(plan["jobs"]), "native result IDs")
    for j in plan["jobs"]:
        verify_job(j)
    return plan
