"""Compute and freeze SHA-256 manifest of GoblinBench v5 packs and specialist_16 before any scoring."""
import hashlib, json, os, pathlib, sys

GB5_PACKS = pathlib.Path(os.environ.get("GB5_PACKS_DIR", "gb5_packs"))
GB5_SRC = pathlib.Path(os.environ.get("GB5_SRC_DIR", "src"))
sys.path.insert(0, str(GB5_SRC))

from datagoblin.goblinbench_v5_03.live_local_qualification import (
    SPECIALIST_ACTION_PROBES,
    SPECIALIST_MATH_PROBES,
)

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_file(p: pathlib.Path) -> str:
    return sha256_bytes(p.read_bytes())

out = {
    "schema": "babygoblin.frozen_goblinbench_manifest.v1",
    "status": "frozen_before_scoring",
    "decoder": {
        "temperature": 0.0,
        "do_sample": False,
        "top_p": 1.0,
        "seed": 0,
        "quantization": "bf16_unrolled_llama24_exact",
        "max_new_tokens_specialist": 64,
        "max_new_tokens_gb5_turn": 256,
        "tool_permissions": "offline_deterministic_replay_only",
        "template": "raw_completion_and_fixed_chatml_separate",
    },
    "suites": {},
}

for split in ("dev8", "public_test_32"):
    mp = GB5_PACKS / split / "manifest.json"
    d = json.loads(mp.read_text(encoding="utf-8"))
    roots = []
    fams = {}
    for r in d["roots"]:
        fams[r["family"]] = fams.get(r["family"], 0) + 1
        roots.append({
            "root_id": r["root_id"],
            "family": r["family"],
            "seed": r["seed"],
            "public_cases_sha256": r["public_cases_sha256"],
            "private_cases_sha256": r["private_cases_sha256"],
        })
    out["suites"][split] = {
        "manifest_sha256": sha256_file(mp),
        "root_count": len(roots),
        "family_counts": dict(sorted(fams.items())),
        "roots": roots,
    }

spec_blob = json.dumps({"math": SPECIALIST_MATH_PROBES, "action": SPECIALIST_ACTION_PROBES}, sort_keys=True).encode("utf-8")
out["suites"]["specialist_16"] = {
    "probes_sha256": sha256_bytes(spec_blob),
    "math_count": len(SPECIALIST_MATH_PROBES),
    "action_count": len(SPECIALIST_ACTION_PROBES),
    "total": len(SPECIALIST_MATH_PROBES) + len(SPECIALIST_ACTION_PROBES),
}

dst = pathlib.Path(os.environ.get("GB5_MANIFEST_OUT", pathlib.Path(__file__).resolve().parent / "frozen_goblinbench_manifest.json"))
dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("Wrote", dst)
print("dev8 sha256:", out["suites"]["dev8"]["manifest_sha256"])
print("public_test_32 sha256:", out["suites"]["public_test_32"]["manifest_sha256"])
print("specialist_16 sha256:", out["suites"]["specialist_16"]["probes_sha256"])
