"""Local-only dev scoring for the pinned operator-owned overnight implementation.

Invoke under the operator's CPU RAM cap. Output contains private per-token data.
No remote loaders, generation, adapter updates or holdout input.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

ARMS = {
    "frozen_aleph": None,
    "ckpt_final": "5f42a6662b356176ba6f53a91275a94566cc8acddd9417be2fbea4115172be5c",
    "ckpt_early": "77aa185fcd8e9322faa4d6da9e6dc46678a06529cfa6e754459ef6ac7e599fd4",
    "ckpt_mid": "b1bed553c7cc42b008dcc69c8038284623ec819aa36082c45985a7e7fa9790f6",
}
SOURCE = "3c134d672c45114542be5941cfb0f043fdde6f264a98ad0d785a42cb65d1ed52"
SPLITS = {
    "wiki": ("5cd5cd656ae146fa5ecbef55f81431c817ea5f8df8d40f809ca7f0faec397e4d", 36),
    "smoldata": ("929d762a3a3b15ca3ebe0a00f66fabd5ffbe308e436d3246f86792be2de0298a", 40),
}


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(file, expected):
    if digest(file) != expected:
        raise ValueError("Source digest mismatch: " + file.name)
    return file


def rows(root, domain):
    sha, n = SPLITS[domain]
    path = verify(root / "data/splits" / f"{domain}_dev.jsonl", sha)
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()[:n]]


def init(root, base, device="cpu"):
    import torch

    verify(base, "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3")
    source = verify(root / "tpu_sft_and_eval.py", SOURCE)
    spec = importlib.util.spec_from_file_location("overnight", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print("verified base", device, "torch", torch.__version__, flush=True)
    return mod, mod.AlephA1BLoRAXLA(base, torch.device(device), grad_checkpoint=False).eval()


def select(m, root, arm):
    m.adapter_enabled = bool(ARMS[arm])
    if m.adapter_enabled:
        m.load_adapter(verify(root / "runs/tpu_sft_01/checkpoints" / (arm + ".safetensors"), ARMS[arm]))


def score(m, r):
    import torch

    with torch.inference_mode():
        return _score(torch, m, r)


def _score(torch, m, r):
    idx = torch.tensor([i for i, b in enumerate(r["loss_mask"]) if i and b], device=m.dev)
    ids = torch.tensor([r["input_ids"]], device=m.dev)
    logits = m.forward_logits(ids)[0, idx - 1].float()
    target = ids[0, idx]
    nll = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    gold = logits.gather(1, target[:, None]).flatten()
    logits.scatter_(1, target[:, None], -torch.inf)
    alt, ids_alt = logits.max(-1)
    return dict(nll=nll.tolist(), margin=(gold - alt).tolist(), alternative=ids_alt.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    _, m = init(args.root, args.base)
    start = time.monotonic()
    for domain in SPLITS:
        data = rows(args.root, domain)
        for arm in ARMS:
            select(m, args.root, arm)
            for i, r in enumerate(data):
                dst = args.out / f"{domain}-{arm}-{i}.json"
                if dst.exists():
                    continue
                v = score(m, r)
                if len(v["nll"]) != r["n_sup_tokens"]:
                    raise ValueError("token accounting")
                tmp = dst.with_suffix(".tmp")
                tmp.write_text(json.dumps(v, allow_nan=False), encoding="utf8")
                tmp.replace(dst)
                if i % 5 == 0 or i + 1 == len(data):
                    print(domain, arm, i + 1, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
