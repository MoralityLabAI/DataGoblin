"""Fetch consumed + in-flight Aleph releases (read-only) for next-450M dedup reference."""
import json, re, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")


def token() -> str:
    raw = open(r"C:\Users\patri\OneDrive\Desktop\hug.txt", encoding="utf-8").read()
    m = re.search(r"hf_[A-Za-z0-9]{20,}", raw)
    return m.group(0) if m else raw.strip()


def main() -> None:
    tok = token()
    api = HfApi(token=tok)
    out = {}
    for repo in ("AlephFunk/aleph-10b-stage-100m-v1", "AlephFunk/aleph-10b-stage-400m-gold-v1"):
        info = api.dataset_info(repo)
        dst = WORK / "prior" / repo.split("/")[1]
        t = time.time()
        snapshot_download(repo, repo_type="dataset", revision=info.sha, local_dir=dst, token=tok, max_workers=8)
        out[repo] = {"revision": info.sha, "local": str(dst), "seconds": round(time.time() - t, 1)}
        print(repo, out[repo], flush=True)
    (WORK / "prior" / "FETCH.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
