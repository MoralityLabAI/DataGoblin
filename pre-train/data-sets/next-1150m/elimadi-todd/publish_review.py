"""Stage review-only corpus bytes in the established private Aleph dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import HfApi, get_token, hf_hub_download


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--batch", required=True)
    a = parser.parse_args()
    out, base = a.out.resolve(), a.baseline.resolve()
    if not re.fullmatch(r"[a-f0-9]{40}-[0-9]+-[0-9]+", a.batch):
        raise ValueError("invalid batch name")
    summary = json.loads((out / "summary.json").read_text())
    initial = json.loads((base / "summary.json").read_text())
    for s in (summary, initial):
        if s["admitted_positions"] != 0 or not s["candidate_tokens"]:
            raise ValueError("empty or admitted review payload")
    files = {}
    for prefix, root in (("new", out), ("initial", base)):
        for name in ("summary.json", "review-candidates.jsonl", "receipts.json", "inventory.jsonl"):
            f = root / name
            if f.is_file():
                files[prefix + "/" + name] = f
        if prefix == "new":
            for f in sorted((root / "papers").glob("*.pdf")):
                files[prefix + "/papers/" + f.name] = f
    local = {rel: digest(path) for rel, path in files.items()}
    receipt = {"schema": "aleph.elimadi-todd.private-review-staging.v1",
               "candidate_tokens_initial": initial["candidate_tokens"],
               "candidate_tokens_incremental": summary["candidate_tokens"],
               "candidate_tokens_combined_after_local_dedup": summary["combined_review_tokens"],
               "admitted_positions": 0,
               "training_ready": False, "members_sha256": local}
    receipt_path = out / "staging-receipt.json"
    if not get_token():
        receipt.update(status="missing_hf_credential", remote_members_verified=False)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        return
    from huggingface_hub import CommitOperationAdd
    api = HfApi()
    repo = "AlephFunk/aleph-next-1150m-candidates-v1"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.dataset_info(repo)
    if not info.private:
        raise ValueError("refusing public candidate destination")
    prefix = "research/elimadi-todd/" + a.batch
    if any(x.startswith(prefix + "/") for x in api.list_repo_files(repo, repo_type="dataset", revision=info.sha)):
        raise ValueError("immutable staging prefix exists")
    ops = [CommitOperationAdd(path_in_repo=prefix + "/" + rel, path_or_fileobj=str(path)) for rel, path in files.items()]
    result = api.create_commit(repo, repo_type="dataset", operations=ops, parent_commit=info.sha,
                               commit_message="Stage Elimadi Todd research review bytes and paper sources")
    if not api.dataset_info(repo, revision=result.oid).private:
        raise ValueError("private destination changed")
    for rel, expected in local.items():
        f = Path(hf_hub_download(repo, prefix + "/" + rel, repo_type="dataset", revision=result.oid))
        if digest(f) != expected:
            raise ValueError("staging readback mismatch: " + rel)
    receipt.update(repo=repo, revision=result.oid, path=prefix, status="private_staging_only",
                   remote_members_verified=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
