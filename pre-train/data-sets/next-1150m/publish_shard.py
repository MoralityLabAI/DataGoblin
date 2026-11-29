"""Publish one locally replayed shard into a *private* HF dataset, with readback.

Does not start or modify training. Requires explicit --repo and --shard.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from verify_custody import HERE, PLAN, check, digest, verify_index, verify_members


def publish(work: Path, repo: str, shard: int):
    from huggingface_hub import HfApi, get_token, hf_hub_download, snapshot_download

    if not get_token():
        raise RuntimeError("HF authentication missing")
    if not 1 <= shard <= len(PLAN["shards"]):
        raise ValueError("shard out of range")
    spec = PLAN["shards"][shard - 1]
    name = f"shard_{shard:02d}"
    local = work / "release" / name
    receipt = json.loads((local / "ADMISSION_RECEIPT.json").read_text())
    replay = json.loads((local / "REPLAY.json").read_text())
    if receipt["status"] != "local_replay_passed_not_training_authorized" or receipt["shard"] != shard:
        raise ValueError("not a locally replayed shard")
    check(HERE / "campaign.json", receipt["campaign_sha256"])
    check(work / "prior" / "index" / "INDEX_RECEIPT.json", receipt["custody_index_sha256"])
    check(local / "REPLAY.json", receipt["replay_sha256"])
    if (receipt["packed_nonpadding_positions"] != spec["positions"]
            or replay["full_groups"] != spec["update_groups"] or not replay["restart_parity_verified"]):
        raise ValueError("shard accounting/replay mismatch")
    if set(verify_members(local)) != set(verify_index(local, "index.json", receipt["index_sha256"], "train")):
        raise ValueError("member/index mismatch")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.dataset_info(repo)
    if not info.private:
        raise ValueError("refusing to upload to nonprivate repository")
    head = info.sha
    files = api.list_repo_files(repo, repo_type="dataset", revision=head)
    old = [f for f in files if f.startswith(name + "/")]
    local_members_sha = digest(local / "MEMBERS.json")
    if old:
        # A matching member ledger may be read back; never overwrite a shard.
        remote = Path(hf_hub_download(repo, name + "/MEMBERS.json", repo_type="dataset", revision=head))
        check(remote, local_members_sha)
        revision = head
    else:
        # Use parent_commit as a lease to avoid races with other uploads.
        res = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(local),
                                path_in_repo=name, parent_commit=head,
                                commit_message=f"Immutable verified {name}")
        revision = res.oid
    remote_info = api.dataset_info(repo, revision=revision)
    if not remote_info.private:
        raise ValueError("remote repository no longer private")
    with tempfile.TemporaryDirectory(dir=work) as td:
        dest = Path(td)
        snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=dest,
                          allow_patterns=[name + "/*"], max_workers=4)
        verify_members(dest / name, local_members_sha)
        verify_index(dest / name, "index.json", receipt["index_sha256"], "train")
    result = {"schema": "aleph.next1150m.remote-receipt.v1", "repo": repo, "revision": revision,
              "shard": shard, "positions": spec["positions"], "members_sha256": local_members_sha,
              "index_sha256": receipt["index_sha256"], "remote_members_verified": True,
              "status": "data_ready_pending_checkpoint_handoff"}
    out = work / "publish_receipts"
    out.mkdir(exist_ok=True)
    (out / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--shard", type=int, required=True)
    a = p.parse_args()
    publish(a.work.resolve(), a.repo, a.shard)
