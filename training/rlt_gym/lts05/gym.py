"""DataGoblin LTS-05 adapter for the pinned MathCan recurrence research gym."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

SOURCE_COMMIT = "f92bfdf1a4a21773823e962c6a48266ac0dce8de"
BLOBS = {
    "transfer.py": "9da800a0fa9dbefd9e29e0b3e88e11a446191a02",
    "navigate.py": "800ef710c349a5e20afd7a17be1388433c65d644",
    "cost_nav.py": "4cf9e52b8c60ab20c95380093a6c2b9c159fa1f9",
    "confirm.py": "15b48a8b8f1212d840cd9453f71c514a28ab4549",
    "train_controller.py": "e53c6b636643381b428195802464383b4c79699b",
    "qualify_local.py": "bacdb8730e1c55afc6c41247e956ec969cc06107",
}
PRIOR = {
    "generated/evaluator.jsonl": "a5ef59d6a0499d5764d25f6af58f36276399384c32599a81e1435b42fe542d73",
    "confirm_generated/private_evaluator.jsonl": "9df971f0ddfd2a1f716d8b6ff56679e2b351e62f161e0c34125750d701d64430",
    "cost_generated/private_fresh.jsonl": "042c3537668e9be0d59227496f163c4ed9c940977e620b3ecc110c087da8fdd9",
}
EVAL_SHA = "3fae1a49dea37931744adb18c71618848e064460692b9ddb137b2c5afcac07e2"
ARMS = ("bare", "verify", "fit", "retrieve")
SCHEMA = "datagoblin.lts05.v1"
FILES = ("private/train_source.jsonl", "private/eval.jsonl", "train/sft.jsonl")
EXPECTED = dict(zip(FILES, (
    "e6b55391e98e41afcd026d279e8fb536cc399f72d34fa196d460a58e8a45606c",
    EVAL_SHA,
    "fff2b41e68c47071b6cf1c1471d4a82859cbb18a62a1d38c637b63f988c72101",
), strict=True))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def pinned_bytes(path, expected):
    data = path.read_bytes()
    if blob(data) != expected:
        # Windows Git may check out LF files as CRLF. Execute only canonical bytes.
        data = data.replace(b"\r\n", b"\n")
    if blob(data) != expected:
        raise ValueError(f"MathCan source blob mismatch: {path.name}")
    return data


@contextmanager
def source_modules(source, regenerate=False):
    """Run only checked source bytes from a temporary snapshot, never modify upstream."""
    data = {name: pinned_bytes(source / name, expected) for name, expected in BLOBS.items()}
    names = {Path(name).stem for name in BLOBS}
    if names.intersection(sys.modules):
        raise RuntimeError("upstream module name collision; use a fresh Python process")
    with tempfile.TemporaryDirectory(prefix="dg-lts05-") as temp:
        for name, content in data.items():
            (Path(temp) / name).write_bytes(content)
        sys.path.insert(0, temp)
        try:
            transfer = importlib.import_module("transfer")
            cost = importlib.import_module("cost_nav")
            qualify = importlib.import_module("qualify_local")
            confirm = importlib.import_module("confirm") if regenerate else None
            yield transfer, cost, qualify, confirm
        finally:
            sys.path.remove(temp)
            for name in names:
                sys.modules.pop(name, None)


def jsonl(rows):
    return b"".join((json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n").encode() for r in rows)


def read_rows(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def load_prior(prior, transfer, cost, confirm):
    if prior is not None:
        blobs = [(prior / path).read_bytes() for path in PRIOR]
    else:
        original = transfer.build()
        confirmed = [r for r in original if r["split"] in ("train", "dev")] + list(confirm.make_fresh())
        fresh, _ = cost.make_fresh(original + confirmed)
        blobs = [jsonl(rows) for rows in (original, confirmed, fresh)]
    for data, (path, expected) in zip(blobs, PRIOR.items(), strict=True):
        if sha(data) != expected:
            raise ValueError(f"prior cohort digest mismatch: {path}")
    return tuple(read_rows(data) for data in blobs)


def train_example(row, transfer):
    cert = transfer.generating_certificate(row["rows"])
    for n, (order, coeffs) in zip(transfer.STAGES, transfer.bm_steps(row["prefix"]), strict=True):
        if order == row["order"] and transfer.verify(cert, order, coeffs):
            action = {"action": "submit", "c": [str(c) for c in coeffs]}
            return {
                "schema_version": SCHEMA, "kind": "synthetic_verified_recurrence_sft", "split": "train",
                "root_id": row["id"], "source_commit": SOURCE_COMMIT,
                "messages": [
                    {"role": "system", "content": "Find a minimal homogeneous backward linear recurrence. "
                     "Return JSON {\"action\":\"submit\",\"c\":[\"1\",...]} with exact rational coefficients."},
                    {"role": "user", "content": json.dumps({"observed": [str(x) for x in row["prefix"][:n]]})},
                    {"role": "assistant", "content": json.dumps(action)},
                ],
                "evidence": {"status": "passed", "verifier": "exact_rational_generating_function",
                             "minimal_order": order, "observations": n, "teacher_kind": "symbolic_oracle"},
            }
    raise ValueError("training root lacks a certified minimal candidate")


def stage(source, out, prior=None):
    if out.exists():
        raise ValueError("stage output must be fresh")
    with source_modules(source, regenerate=prior is None) as (transfer, cost, qualify, confirm):
        original, confirmed, previous = load_prior(prior, transfer, cost, confirm)
        historical = original + [r for r in confirmed if r["split"] == "test"] + previous
        if len(historical) != 490 or len({tuple(r["prefix"]) for r in historical}) != 490:
            raise ValueError("prior roots are incomplete or overlapping")
        train = [r for r in original if r["split"] == "train"]
        fresh = qualify.freeze(historical, 12)
        if len(train) != 120 or len(fresh) != 48 or sha(jsonl(fresh)) != EVAL_SHA:
            raise ValueError("frozen train/eval cohort changed")
        train_ids = {r["id"] for r in train}
        if len(train_ids) != 120 or train_ids.intersection(r["id"] for r in fresh):
            raise ValueError("training/evaluation overlap")
        examples = [train_example(row, transfer) for row in train]
        bank = cost.prepare_bank(train)
        baseline = {}
        for mode in ("every", "overdetermined", "modular_atoms_only"):
            results = [cost.solve(r, transfer.generating_certificate(r["rows"]), bank, mode) for r in fresh]
            baseline[mode] = {"n": len(results), "success": sum(r["ok"] for r in results),
                              **{f"mean_{key}": statistics.mean(r[key] for r in results)
                                 for key in ("terms", "calls", "cpu_ms")}}
        if any(r["success"] != 48 for r in baseline.values()):
            raise ValueError("symbolic qualification failed")
        data = dict(zip(FILES, (jsonl(train), jsonl(fresh), jsonl(examples)), strict=True))
    if {name: sha(content) for name, content in data.items()} != EXPECTED:
        raise ValueError("frozen export digest mismatch")
    (out / "private").mkdir(parents=True)
    (out / "train").mkdir()
    for name, content in data.items():
        (out / name).write_bytes(content)
    receipt = {"schema_version": SCHEMA, "source_commit": SOURCE_COMMIT, "source_blobs": BLOBS,
               "prior_digests": PRIOR, "prior_unique_roots": 490, "train_roots": 120, "eval_roots": 48,
               "train_sft_rows": 120, "files": {name: sha(content) for name, content in data.items()},
               "symbolic_baselines": baseline, "network_calls": 0, "model_calls": 0, "lean_compiled": False,
               "scope": "public deterministic replay; synthetic exact certificates; candidate SFT only"}
    write_json(out / "manifest.json", receipt)
    return receipt


def audit(stage_dir):
    manifest = json.loads((stage_dir / "manifest.json").read_bytes())
    if (manifest.get("schema_version") != SCHEMA or manifest.get("source_commit") != SOURCE_COMMIT
            or manifest.get("source_blobs") != BLOBS or manifest.get("prior_digests") != PRIOR
            or manifest.get("files") != EXPECTED):
        raise ValueError("unexpected stage manifest")
    data = {name: (stage_dir / name).read_bytes() for name in FILES}
    if any(sha(content) != manifest["files"][name] for name, content in data.items()):
        raise ValueError("stage file digest mismatch")
    if sha(data[FILES[1]]) != EVAL_SHA:
        raise ValueError("evaluation cohort changed")
    train, fresh, examples = (read_rows(data[name]) for name in FILES)
    ids = {r["id"] for r in train}
    if (len(train) != 120 or len(ids) != 120 or len(fresh) != 48 or len(examples) != 120
            or any(r.get("split") != "train" for r in train + examples)
            or {r["root_id"] for r in examples} != ids or ids.intersection(r["id"] for r in fresh)
            or {tuple(r["prefix"]) for r in train}.intersection(tuple(r["prefix"]) for r in fresh)):
        raise ValueError("split custody failed")
    return manifest, train, fresh


def guarded_client(base_class, base_url, model, timeout, max_requests, max_wall_seconds):
    class Guarded(base_class):
        def __init__(self):
            super().__init__(base_url, model, timeout)
            self.deadline = time.monotonic() + max_wall_seconds
            self.attempts = 0
            self.failed = False

        def request(self, path, body=None):
            remaining = self.deadline - time.monotonic()
            if remaining <= 0 or (path == "/chat/completions" and self.attempts >= max_requests):
                raise TimeoutError("global collection budget exhausted")
            if path == "/chat/completions":
                self.attempts += 1
            self.timeout = min(timeout, remaining)
            try:
                response = super().request(path, body)
                if path == "/chat/completions" and response.get("model") != self.model:
                    raise ValueError("returned model ID mismatch")
                return response
            except Exception:
                self.failed = True
                raise

        def chat(self, messages, cap, seed):
            try:
                return super().chat(messages, cap, seed)
            except Exception:
                self.failed = True
                raise

    return Guarded()


def collect(args):
    if args.out.exists():
        raise ValueError("collection output must be fresh")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.weights_sha256) or not args.runtime_revision.strip():
        raise ValueError("operator checkpoint SHA-256 and runtime revision required")
    if not (1 <= args.max_requests <= 3840 and 1 <= args.max_wall_seconds <= 21600
            and 1 <= args.timeout <= 180):
        raise ValueError("collection budgets outside supported bounds")
    manifest, train, fresh = audit(args.stage)
    with source_modules(args.source) as (transfer, cost, qualify, _):
        # Recompute all training and evaluation roots before live use; a rehashed altered stage fails.
        original = transfer.build()
        if jsonl(train) != jsonl([r for r in original if r["split"] == "train"]):
            raise ValueError("training library differs from pinned generator")
        if any(train_example(r, transfer) != e for r, e in zip(
                train, read_rows((args.stage / FILES[2]).read_bytes()), strict=True)):
            raise ValueError("training export differs from independently verified source")
        bank = cost.prepare_bank(train)
        if args.mode == "smoke":
            rows = [next(r for r in train if r["family"] == family) for family in sorted({r["family"] for r in train})]
        else:
            rows = fresh
        args.out.mkdir(parents=True)
        receipt = {"schema_version": SCHEMA, "source_commit": SOURCE_COMMIT,
                   "stage_manifest_sha256": sha((args.stage / "manifest.json").read_bytes()),
                   "stage_files": manifest["files"], "mode": args.mode, "model": args.model,
                   "weights_sha256_operator_reported": args.weights_sha256.lower(),
                   "runtime_revision_operator_reported": args.runtime_revision,
                   "scheduled": len(rows) * len(ARMS), "max_requests": args.max_requests,
                   "max_wall_seconds_soft": args.max_wall_seconds, "per_request_timeout": args.timeout,
                   "seed": args.seed, "arms": {}, "status": "blocked_preflight", "chat_requests": 0,
                   "lean_compiled": False, "training_export_eligible": False}
        try:
            client = guarded_client(qualify.LocalClient, args.base_url, args.model, args.timeout,
                                    args.max_requests, args.max_wall_seconds)
            client.preflight()
        except Exception as error:
            receipt["error_type"] = type(error).__name__
            write_json(args.out / "receipt.json", receipt)
            return receipt
        records = {arm: [] for arm in ARMS}
        # Task-major pairing, so a resource stop does not deliberately favor a full arm.
        with (args.out / "private_events.jsonl").open("xb") as stream:
            for row in rows:
                for arm in ARMS:
                    if client.failed or client.attempts >= args.max_requests or time.monotonic() >= client.deadline:
                        break
                    record = qualify.run_episode(row, bank, arm, client, args.seed, 20, 4096, 512)
                    records[arm].append(record)
                    stream.write(jsonl([record]))
                    stream.flush()
                if client.failed or client.attempts >= args.max_requests or time.monotonic() >= client.deadline:
                    break
        for arm, values in records.items():
            stats = qualify.summarize(values) if values else {"n": 0, "success": 0}
            receipt["arms"][arm] = {**stats, "scheduled": len(rows), "missing": len(rows)-len(values)}
        receipt["chat_requests"] = client.attempts
        receipt["status"] = (
            "transport_error" if client.failed else
            "complete" if sum(map(len, records.values())) == receipt["scheduled"] else "partial"
        )
        write_json(args.out / "receipt.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("stage")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--prior", type=Path)
    check = sub.add_parser("audit")
    check.add_argument("--stage", type=Path, required=True)
    live = sub.add_parser("collect")
    for name in ("source", "stage", "out"):
        live.add_argument(f"--{name}", type=Path, required=True)
    live.add_argument("--mode", choices=("smoke", "eval"), required=True)
    live.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    live.add_argument("--model", required=True)
    live.add_argument("--weights-sha256", required=True)
    live.add_argument("--runtime-revision", required=True)
    live.add_argument("--seed", type=int, default=0)
    live.add_argument("--max-requests", type=int, default=320)
    live.add_argument("--max-wall-seconds", type=int, default=900)
    live.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.command == "stage":
        result = stage(args.source, args.out, args.prior)
    elif args.command == "audit":
        result, _, _ = audit(args.stage)
    else:
        result = collect(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 2 if result.get("status") in ("blocked_preflight", "transport_error", "partial") else 0


if __name__ == "__main__":
    raise SystemExit(main())
