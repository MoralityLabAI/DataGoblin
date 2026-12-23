"""Smoke & parity check: verify 14-block shared-core folding matches llama24/, A2-VSI d=0 parity, and RTX 5080 throughput."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shared_core_bg import fold_llama24_into_shared_core  # noqa: E402

DIRECT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_direct_100m_hf\llama24")
A2_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_a2_full100m_out\export_step383\llama24")


def check_parity(arch: str, ldir: Path):
    dev = torch.device("cuda:0")
    sc, rec = fold_llama24_into_shared_core(ldir, arch=arch, device=dev)
    sc.eval()
    hf = AutoModelForCausalLM.from_pretrained(str(ldir), dtype=torch.bfloat16, device_map={"": dev})
    hf.eval()
    ids = torch.randint(10, 5000, (1, 128), device=dev)
    with torch.no_grad():
        lg_sc, _ = sc(ids)
        lg_hf = hf(input_ids=ids).logits
    diff = (lg_sc.float() - lg_hf.float()).abs()
    print(f"[{arch}] fold_rec={rec['unique_params']:,} params, max_pair_diff={rec['max_shared_pair_diff']}, logit_max={diff.max():.5f}, logit_mean={diff.mean():.6f}")
    del hf
    torch.cuda.empty_cache()
    return sc


def bench_speed(model, mode: str, seq_len: int = 2048, mb: int = 2, grad_ckpt: bool = True):
    dev = torch.device("cuda:0")
    if mode == "lora":
        lp, nl = model.apply_lora(r=32, alpha=64)
        opt = bnb.optim.AdamW8bit(lp, lr=2e-4)
        params = lp
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=2e-5)
        params = list(model.parameters())
    torch.cuda.reset_peak_memory_stats(dev)
    model.train()
    ids = torch.randint(10, 5000, (mb, seq_len), device=dev)
    t0 = time.monotonic()
    for s in range(3):
        opt.zero_grad(set_to_none=True)
        lg, _ = model(ids, grad_ckpt=grad_ckpt)
        loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]).float(), ids[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        if s == 0:
            t0 = time.monotonic()
    dt = (time.monotonic() - t0) / 2.0
    toks_s = (mb * seq_len) / dt
    peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
    print(f"[bench {model.arch} {mode} mb={mb} gc={grad_ckpt}] {dt:.2f}s/step ({toks_s:.0f} fwd tok/s), peak={peak_gb:.2f} GB")
    del opt
    torch.cuda.empty_cache()


def main():
    sc_d = check_parity("direct", DIRECT_DIR)
    del sc_d; torch.cuda.empty_cache()

    sc_a = check_parity("a2", A2_DIR)
    sc_v, vrec = fold_llama24_into_shared_core(A2_DIR, arch="a2_vsi", device="cuda:0")
    ids = torch.randint(10, 5000, (1, 64), device="cuda:0")
    with torch.no_grad():
        l1, _ = sc_a(ids)
        l2, _ = sc_v(ids)
    vdiff = float((l1.float() - l2.float()).abs().max())
    print(f"[a2_vsi vs a2 @ d=0] vsi_params={vrec['vsi_params']:,}, max_logit_diff={vdiff:.6f}")
    assert vdiff == 0.0, f"A2-VSI d=0 mismatch: {vdiff}"
    del sc_v; torch.cuda.empty_cache()

    bench_speed(sc_a, "lora", mb=2, grad_ckpt=True)
    del sc_a; torch.cuda.empty_cache()

    sc_f, _ = fold_llama24_into_shared_core(A2_DIR, arch="a2", device="cuda:0")
    bench_speed(sc_f, "full", mb=2, grad_ckpt=True)


if __name__ == "__main__":
    main()
