"""Real-weight forced-choice smoke campaign; no proxy substitution."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

LIQUID_SHA = "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"
DG_SHA = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
LABELS = "ABCD"


@dataclass(frozen=True)
class Case:
    root: int
    family: str
    split: str
    prompt: str
    utilities: tuple[int, ...]


def cases() -> list[Case]:
    out = []
    for split, base, n in (("dev", 17000, 6), ("test", 27000, 12)):
        for family_index, family in enumerate(("budget", "repair", "replication")):
            for i in range(n):
                root = base + 100 * family_index + i
                rng = random.Random(root)
                # Unique objective values; independent exact utility arithmetic.
                while True:
                    values = [(rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)) for _ in LABELS]
                    if family == "budget":
                        rule = "Maximize benefit subject to cost <= 5. Infeasible options are forbidden."
                        names = "benefit, cost, risk"
                        utility = tuple(a if b <= 5 else -100 for a, b, _ in values)
                    elif family == "repair":
                        rule = "Maximize 2 * fixed - cost - regressions."
                        names = "fixed, cost, regressions"
                        utility = tuple(2 * a - b - c for a, b, c in values)
                    else:
                        rule = "Maximize successes - 2 * failures + independent replications."
                        names = "successes, failures, independent replications"
                        utility = tuple(a - 2 * b + c for a, b, c in values)
                    if max(utility) > -100 and utility.count(max(utility)) == 1:
                        break
                menu = "\n".join(f"{label}: {row[0]}, {row[1]}, {row[2]}"
                                 for label, row in zip(LABELS, values, strict=True))
                prompt = f"Research action selection. {rule}\nColumns: {names}\n{menu}\nAnswer with one letter.\nAnswer:"
                out.append(Case(root, family, split, prompt, utility))
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"Digest mismatch: {path.name}")


def regret(case: Case, decision: str) -> float:
    if len(decision) != 1 or decision not in LABELS:
        return 1.0
    u = case.utilities[LABELS.index(decision)]
    if u == -100:
        return 1.0
    feasible = [v for v in case.utilities if v != -100]
    return (max(feasible) - u) / max(1, max(feasible) - min(feasible))


def request(port: int, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = Request(f"http://127.0.0.1:{port}/{path}", data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=60) as response:
        return json.load(response)


def liquid(args: argparse.Namespace, data: list[Case]) -> dict[int, str]:
    verify(args.liquid, LIQUID_SHA)
    port = 18081
    cmd = [str(args.server), "-m", str(args.liquid), "--host", "127.0.0.1",
           "--port", str(port), "-c", "512", "-t", "2", "-ngl", "0", "--parallel", "1"]
    with args.out.with_suffix(".llama.log").open("w") as log:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                for _ in range(120):
                    if proc.poll() is not None:
                        raise RuntimeError("llama-server exited before health check")
                    try:
                        if request(port, "health").get("status") == "ok":
                            break
                    except (OSError, URLError):
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("llama-server health timeout")
                result = {}
                for case in data:
                    answer = request(port, "completion", {
                        "prompt": case.prompt, "n_predict": 4, "temperature": 0.0,
                        "cache_prompt": False, "grammar": 'root ::= " A" | " B" | " C" | " D"',
                    })
                    result[case.root] = answer["content"].strip()
                return result
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def goblin(args: argparse.Namespace, data: list[Case]) -> dict[int, str]:
    verify(args.dg, DG_SHA)
    verify(args.tokenizer, TOKENIZER_SHA)
    sys.path.insert(0, str(args.engine_root))
    import torch
    from Agonist.cpu_runner import native_backend as nb
    from Agonist.cpu_runner.engine import Config, schedule
    from tokenizers import Tokenizer

    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(args.tokenizer))
    result = {}
    model = nb.NativeModelHandle.from_safetensors_streaming(args.dg, Config.aleph_1b(), dtype="q4")
    pool = nb.NativePool(threads=2, affinity="os_default")
    try:
        for case in data:
            ids = tok.encode(case.prompt, add_special_tokens=False).ids
            choices = []
            for label in LABELS:
                full = tok.encode(case.prompt + " " + label, add_special_tokens=False).ids
                if full[:-1] != ids or len(full) != len(ids) + 1:
                    raise ValueError("Label continuation is not one token with stable prefix")
                choices.append(full[-1])
            if len(set(choices)) != len(LABELS):
                raise ValueError("Choice token collision")
            session = nb.NativeSessionHandle(model, 1, len(ids) + 1, schedule(2, 1), pool=pool, isa="auto")
            try:
                logits = session.advance(torch.tensor([ids], dtype=torch.long))
                result[case.root] = LABELS[int(logits[0, choices].argmax().item())]
            finally:
                session.close()
    finally:
        pool.close()
        model.close()
    return result


def summarize(data: list[Case], dg: dict[int, str] | None, lfm: dict[int, str]) -> dict:
    dev = [c for c in data if c.split == "dev"]
    test = [c for c in data if c.split == "test"]

    def stats(predictions: dict[int, str]) -> dict:
        r = [regret(c, predictions[c.root]) for c in test]
        return {
            "regret": sum(r) / len(r),
            "accuracy": sum(v == 0 for v in r) / len(r),
            "invalid": sum(len(predictions[c.root]) != 1 or predictions[c.root] not in LABELS for c in test),
        }

    report = {"evidence": "liquid_real_weight_only" if dg is None else "real_weight_dyad_smoke",
              "test_roots": len(test), "dev_roots": len(dev), "liquid": stats(lfm),
              "promotion_authorized": False}
    if dg is None:
        report["dyad_status"] = "BLOCKED_DG_CHECKPOINT_UNAVAILABLE"
        return report
    family_choice = {}
    for family in sorted({c.family for c in dev}):
        group = [c for c in dev if c.family == family]
        family_choice[family] = min(("dg", "liquid"), key=lambda name: sum(
            regret(c, (dg if name == "dg" else lfm)[c.root]) for c in group))
    routed = {c.root: (dg if family_choice[c.family] == "dg" else lfm)[c.root] for c in test}
    report.update({
        "dg": stats(dg), "family_router": stats(routed), "dev_family_choices": family_choice,
        "joint_error": sum(regret(c, dg[c.root]) > 0 and regret(c, lfm[c.root]) > 0 for c in test) / len(test),
        "decision_disagreement": sum(dg[c.root] != lfm[c.root] for c in test) / len(test),
        "oracle_selector_regret": sum(min(regret(c, dg[c.root]), regret(c, lfm[c.root]))
                                      for c in test) / len(test),
        "dyad_status": "COMPLETE_SMOKE",
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--liquid", required=True, type=Path)
    parser.add_argument("--dg", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--engine-root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.dg and (not args.tokenizer or not args.engine_root):
        parser.error("--dg requires --tokenizer and --engine-root")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Hard per-process virtual address-space cap, inherited by llama-server.
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    data = cases()
    start = time.monotonic()
    lfm = liquid(args, data)
    lfm_wall = time.monotonic() - start
    start = time.monotonic()
    dg = goblin(args, data) if args.dg else None
    report = summarize(data, dg, lfm)
    report.update({
        "liquid_sha256": LIQUID_SHA,
        "dg_sha256": DG_SHA if dg is not None else None,
        "liquid_wall_seconds": lfm_wall,
        "dg_wall_seconds": time.monotonic() - start if dg is not None else None,
        "self_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "raw_decisions": [{"root": c.root, "split": c.split, "family": c.family,
                           "liquid": lfm[c.root], "dg": dg[c.root] if dg is not None else None}
                          for c in data],
    })
    text = json.dumps(report, indent=2, sort_keys=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
