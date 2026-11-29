"""Upload a verified shard_NN directory to private HF dataset AlephFunk/aleph-next-450m-v1."""
import re, sys
from pathlib import Path
from huggingface_hub import HfApi

REPO = "AlephFunk/aleph-next-450m-v1"
WORK = Path(r"C:\Users\patri\aleph-next-450m-work")


def token() -> str:
    raw = open(r"C:\Users\patri\OneDrive\Desktop\hug.txt", encoding="utf-8").read()
    m = re.search(r"hf_[A-Za-z0-9]{20,}", raw)
    return m.group(0) if m else raw.strip()


def main() -> int:
    tok = token()
    api = HfApi(token=tok)
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    for k_str in sys.argv[1:]:
        k = int(k_str)
        d = WORK / "release" / f"shard_{k:02d}"
        if not (d / "MEMBERS.json").is_file():
            raise FileNotFoundError(d / "MEMBERS.json")
        res = api.upload_folder(
            folder_path=str(d),
            path_in_repo=f"shard_{k:02d}",
            repo_id=REPO,
            repo_type="dataset",
            commit_message=f"Release verified immutable shard_{k:02d} (50,069,504 positions)",
            ignore_patterns=["ASSIGNED.json"],
        )
        print(f"shard_{k:02d} uploaded: {res.commit_url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
