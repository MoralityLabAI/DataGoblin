"""Exact matched-compute local RTX 5080 trainer for `arm_w1_west_annot_v1`.

Zero architecture or BPD changes; exact hyperparameter parity with `arm_u2_balanced`:
  - Parent: aleph_a_1b_s104_native_bf16.safetensors (c7b02853409f...)
  - 1,536 x 8K = 12,582,912 forward positions (96 steps @ 16 pps)
  - 4,184,554 supervised tokens (113/113 bit-exact anchor = 857,867 = 20.501%)
  - bf16_kahan, q_chunk=512, ce_chunk=256, micro_bs=1, lr=1.5e-5, start/min_lr=2e-6, warmup=6, seed=20261222.
Launch ONLY via `vramorama.exe run --vram 14800 --owner w02-train-w1 -- ...` (respecting existing leases).
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import json
import pathlib
import sys
import time

import numpy as np
import torch

AB = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-ab-25m-8k")
P6 = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-tpu-prime-logic-overnight")
PARENT = pathlib.Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_native_bf16.safetensors")
PARENT_SHA = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"
ARM = "arm_w1_west_annot_v1"
OUT = AB / "out_w1_west_local"
OUT.mkdir(parents=True, exist_ok=True)


def _verify_pack(arm_dir: pathlib.Path, expected_packs: int) -> tuple[dict[str, object], set[bytes]]:
    m = json.loads((arm_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    ids = np.load(arm_dir / "input_ids.npy")
    msk = np.load(arm_dir / "loss_mask.npy")
    n_p = int(m["total_packs"])
    assert n_p == expected_packs, f"{arm_dir.name} packs {n_p} != {expected_packs}"
    assert ids.shape == msk.shape == (n_p, 8192)
    doc0_viol = sup_sum = 0
    anc_hashes: set[bytes] = set()
    with (arm_dir / "pack_index.jsonl").open("r", encoding="utf-8") as f:
        for pid, ln in enumerate(f):
            o = json.loads(ln)
            pos = 0
            for dl in o["doc_lengths"]:
                if int(msk[pid, pos]) != 0:
                    doc0_viol += 1
                pos += int(dl)
            sup_sum += int(msk[pid].sum())
            if o["is_anchor"]:
                anc_hashes.add(hashlib.sha256(ids[pid].tobytes() + msk[pid].tobytes()).digest())
    assert doc0_viol == 0 and sup_sum == m["supervised_tokens"] == int(msk[:, 1:].sum())
    return {
        "arm_name": m["arm_name"],
        "packs": n_p,
        "total_positions": n_p * 8192,
        "supervised_tokens": sup_sum,
        "anchor_share_pct": m["anchor_share_pct"],
        "doc0_violations": doc0_viol,
    }, anc_hashes


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required!"
    print(f"[w1-local] {torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB", flush=True)

    ra, ha = _verify_pack(AB / "packs" / "arm_a_pilot64_8k", 1024)
    ru2, hu2 = _verify_pack(AB / "packs" / "arm_u2_balanced", 1536)
    rw1, hw1 = _verify_pack(AB / "packs" / ARM, 1536)
    assert ha == hu2 == hw1 and len(hw1) == 113, "Anchor NOT bit-exact 113/113!"
    assert ra["supervised_tokens"] == ru2["supervised_tokens"] == rw1["supervised_tokens"] == 4184554
    assert ru2["total_positions"] == rw1["total_positions"] == 12582912
    ver = {
        "verified": True,
        "anchor_bit_exact_113_of_113": True,
        "equal_compute_vs_U2": True,
        "equal_sup_vs_A_U2": True,
        "A": ra, "U2": ru2, "W1": rw1,
    }
    (OUT / "w1_batch_verification.json").write_text(json.dumps(ver, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ver, indent=2), flush=True)

    arm_out = OUT / ARM
    arm_out.mkdir(parents=True, exist_ok=True)
    if (arm_out / f"{ARM}_final_weights.safetensors").is_file() and (arm_out / f"{ARM}_tpu_train_receipt.json").is_file():
        print(f"[w1-local] SKIP {ARM}: already completed", flush=True)
        return 0

    if str(P6) not in sys.path:
        sys.path.insert(0, str(P6))
    import aleph_full_tied_8k_tpu_train as trainer
    importlib.reload(trainer)

    orig_cls = trainer.FullTiedAlephLongCtx

    class LowMemAleph(orig_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("ce_chunk", 256)
            super().__init__(*args, **kwargs)

    trainer.FullTiedAlephLongCtx = LowMemAleph

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.run_full_tied_shard(
        base_weights_path=PARENT,
        expected_base_sha=PARENT_SHA,
        arm_dir=AB / "packs" / ARM,
        out_dir=arm_out,
        arm_name=ARM,
        resume_optimizer=None,
        rope_theta=1_000_000.0,
        q_chunk=512,
        opt_precision="bf16_kahan",
        lr=1.5e-5,
        start_lr=2.0e-6,
        min_lr=2.0e-6,
        warmup_steps=6,
        packs_per_step=16,
        micro_bs=1,
        seed=20261222,
        save_mid=False,
    )
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[w1-local] === FINISHED {ARM} in {time.time() - t0:.1f}s | peak_alloc={peak_gb:.2f} GiB ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
