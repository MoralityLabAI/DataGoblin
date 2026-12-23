"""Silico GPU Overnight Full-Tied BF16 Hybrid Muon Trainer for Aleph-A-1B (`2K` & `8K`).

Runs seamlessly on single-GPU NVIDIA CUDA nodes (H100/A100/L40S/5080):
  - Auto-selects `fp32_master` on >= 36 GiB VRAM, `bf16_kahan` on < 36 GiB VRAM
  - Supports BOTH sharded (`input_ids_XXXX.npy` / `loss_mask_XXXX.npy`) and single-file (`input_ids.npy` / `loss_mask.npy`)
    private HF dataset repos, verifying every SHA-256 against `manifest.json`
  - Uses native Flash/SDPA `is_causal=True` (zero explicit mask tensor)
  - Trains ALL 999,352,320 tied 14->24 parameters (`ALEPH_SCHEDULE_R2`) with `hybrid_muon`
    (`q/kp/v/o/gate/up/down` on Newton-Schulz Muon5, Moonlight RMS `0.2`, `beta=0.95` Nesterov;
     `embed/norm/n1/n2` on AdamW)
  - Logs per-layer `upd_rms_ratio`, NLL, gnorm, tok/s, and banks resumable HF checkpoints every `bank_every_steps`
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import time
import urllib.request
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from muon_pion_opt import HybridMuonPionAdamW, aleph_param_routing

SCHEDULE_R2: Tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
BLOCK_ATTRS: Tuple[str, ...] = ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down")
EXPECTED_PARAMS = 999_352_320


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _apply_rope_interleaved_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    a, b = xf[..., ::2], xf[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def download_verified(url: str, dst: pathlib.Path, expected_sha: str, hf_token: str) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and (not expected_sha or sha256_file(dst) == expected_sha):
        return dst
    dst.unlink(missing_ok=True)
    for attempt in range(5):
        try:
            hdrs = {"User-Agent": "python-urllib/silico-aleph"}
            if hf_token and "huggingface.co" in url:
                hdrs["Authorization"] = f"Bearer {hf_token}"
            req = urllib.request.Request(url, headers=hdrs)
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=900) as r, dst.open("wb") as f:
                while True:
                    ch = r.read(4 << 20)
                    if not ch:
                        break
                    f.write(ch)
                    h.update(ch)
            got = h.hexdigest()
            if expected_sha and got != expected_sha:
                raise RuntimeError(f"SHA mismatch {dst.name}: {got} != {expected_sha}")
            return dst
        except Exception as e:
            dst.unlink(missing_ok=True)
            if attempt == 4:
                raise
            print(f"[dl] retry {attempt+1} {dst.name}: {e}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


class TiedAlephBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, ff_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.dim, self.n_heads, self.n_kv_heads = dim, n_heads, n_kv_heads
        self.head_dim = dim // n_heads
        self.n1 = nn.Parameter(torch.empty(dim, dtype=dtype))
        self.n2 = nn.Parameter(torch.empty(dim, dtype=dtype))
        self.q = nn.Parameter(torch.empty(dim, dim, dtype=dtype))
        self.kp = nn.Parameter(torch.empty(n_kv_heads * self.head_dim, dim, dtype=dtype))
        self.v = nn.Parameter(torch.empty(n_kv_heads * self.head_dim, dim, dtype=dtype))
        self.o = nn.Parameter(torch.empty(dim, dim, dtype=dtype))
        self.gate = nn.Parameter(torch.empty(ff_dim, dim, dtype=dtype))
        self.up = nn.Parameter(torch.empty(ff_dim, dim, dtype=dtype))
        self.down = nn.Parameter(torch.empty(dim, ff_dim, dtype=dtype))


class FullTiedAlephCUDA(nn.Module):
    def __init__(
        self,
        base_sd: dict[str, torch.Tensor],
        device: torch.device,
        *,
        max_seq_len: int = 8192,
        rope_theta: float = 1_000_000.0,
        ce_chunk: int = 512,
        param_dtype: torch.dtype = torch.float32,
        use_ckpt: bool = True,
    ) -> None:
        super().__init__()
        self.E, self.H, self.KV_H, self.Dh = 2048, 16, 4, 128
        self.kv_groups = self.H // self.KV_H
        self.norm_eps = float(torch.finfo(torch.float32).eps)
        self.ce_chunk = ce_chunk
        self.use_ckpt = use_ckpt

        self.embed = nn.Parameter(base_sd["embed.weight"].to(device=device, dtype=param_dtype).contiguous())
        self.norm = nn.Parameter(base_sd["norm.weight"].to(device=device, dtype=param_dtype).contiguous())
        self.blocks = nn.ModuleList()
        for i in range(14):
            ff = 8192 if i in (0, 11, 12, 13) else 8960
            blk = TiedAlephBlock(self.E, self.H, self.KV_H, ff, dtype=param_dtype).to(device)
            with torch.no_grad():
                for attr in BLOCK_ATTRS:
                    getattr(blk, attr).copy_(base_sd[f"blocks.{i}.{attr}.weight"].to(device=device, dtype=param_dtype))
            self.blocks.append(blk)
        assert sum(p.numel() for p in self.parameters()) == EXPECTED_PARAMS

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.Dh, 2, dtype=torch.float32, device=device) / self.Dh))
        pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", freqs.cos().to(torch.float32), persistent=False)
        self.register_buffer("sin_table", freqs.sin().to(torch.float32), persistent=False)

    def _visit(self, x: torch.Tensor, blk_idx: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, E = x.shape
        blk = self.blocks[blk_idx]
        h = _rms_norm(x, blk.n1, self.norm_eps).to(torch.bfloat16)
        q = F.linear(h, blk.q.to(torch.bfloat16)).view(B, S, self.H, self.Dh).transpose(1, 2)
        k = F.linear(h, blk.kp.to(torch.bfloat16)).view(B, S, self.KV_H, self.Dh).transpose(1, 2)
        v = F.linear(h, blk.v.to(torch.bfloat16)).view(B, S, self.KV_H, self.Dh).transpose(1, 2)
        q = _apply_rope_interleaved_fp32(q, cos, sin)
        k = _apply_rope_interleaved_fp32(k, cos, sin)
        ay = F.scaled_dot_product_attention(q, k.repeat_interleave(self.kv_groups, 1), v.repeat_interleave(self.kv_groups, 1), is_causal=True)
        x = x + F.linear(ay.transpose(1, 2).contiguous().view(B, S, E), blk.o.to(torch.bfloat16))
        h2 = _rms_norm(x, blk.n2, self.norm_eps).to(torch.bfloat16)
        g = F.linear(h2, blk.gate.to(torch.bfloat16))
        u = F.linear(h2, blk.up.to(torch.bfloat16))
        return x + F.linear(F.silu(g) * u, blk.down.to(torch.bfloat16))

    def _ce_chunk(self, xc: torch.Tensor, yc: torch.Tensor, emb_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(xc.to(torch.bfloat16), emb_bf16)
        pt = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yc, ignore_index=-100, reduction="none")
        m = (yc != -100).float()
        return (pt * m).sum(), m.sum()

    def forward_loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        S = input_ids.size(1)
        cos = self.cos_table[:S].view(1, 1, S, -1)
        sin = self.sin_table[:S].view(1, 1, S, -1)
        x = F.embedding(input_ids, self.embed.to(torch.bfloat16))
        for blk_idx in SCHEDULE_R2:
            if self.use_ckpt:
                x = checkpoint(self._visit, x, blk_idx, cos, sin, use_reentrant=False)
            else:
                x = self._visit(x, blk_idx, cos, sin)
        x = _rms_norm(x, self.norm, self.norm_eps)
        x_s, y_s = x[:, :-1, :].contiguous(), labels[:, 1:].contiguous()
        emb_bf16 = self.embed.to(torch.bfloat16)
        tot_l = torch.zeros((), dtype=torch.float32, device=x.device)
        tot_c = torch.zeros((), dtype=torch.float32, device=x.device)
        for c0 in range(0, x_s.size(1), self.ce_chunk):
            xc = x_s[:, c0 : c0 + self.ce_chunk, :]
            yc = y_s[:, c0 : c0 + self.ce_chunk].reshape(-1)
            if self.use_ckpt:
                ls, cs = checkpoint(self._ce_chunk, xc, yc, emb_bf16, use_reentrant=False)
            else:
                ls, cs = self._ce_chunk(xc, yc, emb_bf16)
            tot_l = tot_l + ls
            tot_c = tot_c + cs
        return tot_l, tot_c

    def save_tied_bf16(self, path: pathlib.Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd: dict[str, torch.Tensor] = {
            "embed.weight": self.embed.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "norm.weight": self.norm.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        }
        for i in range(14):
            blk = self.blocks[i]
            for attr in BLOCK_ATTRS:
                sd[f"blocks.{i}.{attr}.weight"] = getattr(blk, attr).detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        save_file(sd, str(path))
        return sha256_file(path)


def _lr_at(step: int, total_steps: int, warmup: int, start_lr: float, peak_lr: float, min_lr: float) -> float:
    if warmup > 0 and step <= warmup:
        return start_lr + (peak_lr - start_lr) * (float(step) / float(warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_lr + (peak_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-name", required=True)
    ap.add_argument("--dataset-repo", required=True)
    ap.add_argument("--hf-bank-repo", default="AlephFunk/aleph-10b-stage-100m-checkpoints")
    ap.add_argument("--hf-bank-prefix", required=True)
    ap.add_argument("--base-weights-url", required=True)
    ap.add_argument("--base-weights-sha", required=True)
    ap.add_argument("--resume-opt-url", default="")
    ap.add_argument("--resume-opt-sha", default="")
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--start-pack-off", type=int, default=0)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--total-horizon-steps", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--packs-per-step", type=int, default=32)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--peak-lr", type=float, default=2.0e-5)
    ap.add_argument("--start-lr", type=float, default=2.0e-6)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--bank-every-steps", type=int, default=500)
    ap.add_argument("--no-remat", action="store_true", help="Disable activation checkpointing (recommended on >= 70 GiB H100/A100-80G)")
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("./silico_work"))
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    assert hf_token, "HF_TOKEN env var is required (do not hardcode or print!)"
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=hf_token)
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    kahan_mode = vram_gb < 36.0
    p_dtype = torch.bfloat16 if kahan_mode else torch.float32
    use_ckpt = not args.no_remat
    print(f"[{args.stage_name}] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) -> param_dtype={p_dtype} kahan={kahan_mode} remat={use_ckpt}", flush=True)

    wdir = args.work_dir / args.stage_name
    cache = wdir / "cache"
    out = wdir / "out"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    base_p = download_verified(args.base_weights_url, wdir / "base_weights.safetensors", args.base_weights_sha, hf_token)
    base_sd = load_file(str(base_p), device="cpu")
    model = FullTiedAlephCUDA(base_sd, dev, max_seq_len=max(8192, args.seq_len), param_dtype=p_dtype, use_ckpt=use_ckpt)
    del base_sd
    gc.collect()
    model.train()

    ms, ad, an = aleph_param_routing(model.named_parameters(), num_q_heads=model.H, num_kv_heads=model.KV_H, per_head_attn=False)
    opt = HybridMuonPionAdamW(ms, ad, an, mode="hybrid_muon", lr=args.peak_lr, adam_lr=args.peak_lr, muon_beta=0.95, nesterov=True, weight_decay=args.weight_decay, rms_match=0.2, kahan_bf16=kahan_mode)
    if args.resume_opt_url:
        rp = download_verified(args.resume_opt_url, wdir / "resume_opt.pt", args.resume_opt_sha, hf_token)
        ck = torch.load(str(rp), map_location="cpu", weights_only=False)
        opt.load_state_dict(ck["optimizer_state_dict"])
        for st in opt.state.values():
            for k, v in list(st.items()):
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(dev)
        del ck
        gc.collect()
        print(f"[{args.stage_name}] Resumed optimizer from {args.resume_opt_sha[:12]}", flush=True)

    # Load manifest (supports sharded manifest.json OR single input_ids.npy/loss_mask.npy)
    man_p = download_verified(f"https://huggingface.co/datasets/{args.dataset_repo}/resolve/main/manifest.json", cache / "manifest.json", "", hf_token)
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if "shards" in man and man["shards"]:
        shards = man["shards"]
    else:
        art = man.get("artifacts", {})
        shards = [{
            "shard": "0000",
            "input_ids": {"file": "input_ids.npy", "sha256": art.get("input_ids.npy", {}).get("sha256", "")},
            "loss_mask": {"file": "loss_mask.npy", "sha256": art.get("loss_mask.npy", {}).get("sha256", "")},
        }]

    tot_steps = args.total_horizon_steps
    if tot_steps <= 0:
        tot_packs = sum(int(s.get("packs", 0)) for s in shards) or int(man.get("total_packs", 1000))
        tot_steps = max(1, tot_packs // args.packs_per_step)

    step = args.start_step
    s_idx = args.start_shard
    p_off = args.start_pack_off
    pos_seen = 0
    sup_seen = 0
    log: list[dict[str, Any]] = []
    t0 = time.time()

    def _bank(tag: str, save_opt: bool = True) -> dict[str, Any]:
        wp = out / f"{args.stage_name}_{tag}_weights.safetensors"
        wsha = model.save_tied_bf16(wp)
        ops = [CommitOperationAdd(path_in_repo=f"{args.hf_bank_prefix}/{tag}/{wp.name}", path_or_fileobj=str(wp))]
        op: Optional[pathlib.Path] = None
        osha = ""
        if save_opt:
            op = out / f"{args.stage_name}_{tag}_optimizer.pt"
            torch.save({"step": step, "shard_idx": s_idx, "pack_offset": p_off, "weights_sha256": wsha,
                        "optimizer_state_dict": {k: ({sk: sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()} if isinstance(v, dict) else v) for k, v in opt.state_dict().items()}}, str(op))
            osha = sha256_file(op)
            ops.append(CommitOperationAdd(path_in_repo=f"{args.hf_bank_prefix}/{tag}/{op.name}", path_or_fileobj=str(op)))
        cur = {"stage": args.stage_name, "tag": tag, "step": step, "shard_idx": s_idx, "pack_offset": p_off, "pos_seen_stage": pos_seen, "sup_seen_stage": sup_seen, "weights_sha256": wsha, "optimizer_sha256": osha}
        cp = out / "cursor_state.json"
        cp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        ops.append(CommitOperationAdd(path_in_repo=f"{args.hf_bank_prefix}/{tag}/cursor_state.json", path_or_fileobj=str(cp)))
        ci = api.create_commit(repo_id=args.hf_bank_repo, repo_type="model", operations=ops, commit_message=f"Silico bank {args.stage_name} {tag} step={step}")
        cur["revision"] = ci.oid
        cur["weights_url"] = f"https://huggingface.co/{args.hf_bank_repo}/resolve/{ci.oid}/{args.hf_bank_prefix}/{tag}/{wp.name}"
        if op:
            cur["optimizer_url"] = f"https://huggingface.co/{args.hf_bank_repo}/resolve/{ci.oid}/{args.hf_bank_prefix}/{tag}/{op.name}"
        cp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        (out / "latest_bank.json").write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        print(f"[hf-bank:{args.stage_name}:{tag}] rev={ci.oid} w={wsha[:12]} step={step}", flush=True)
        wp.unlink(missing_ok=True)
        if op:
            op.unlink(missing_ok=True)
        return cur

    while s_idx < len(shards):
        sh = shards[s_idx]
        ip = download_verified(f"https://huggingface.co/datasets/{args.dataset_repo}/resolve/main/{sh['input_ids']['file']}", cache / sh["input_ids"]["file"], sh["input_ids"].get("sha256", ""), hf_token)
        mp = download_verified(f"https://huggingface.co/datasets/{args.dataset_repo}/resolve/main/{sh['loss_mask']['file']}", cache / sh["loss_mask"]["file"], sh["loss_mask"].get("sha256", ""), hf_token)
        ids_np = np.load(ip)
        msk_np = np.load(mp)
        n_p, S = ids_np.shape
        while p_off + args.packs_per_step <= n_p:
            step += 1
            cur_lr = _lr_at(step, tot_steps, args.warmup_steps, args.start_lr, args.peak_lr, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            si = ids_np[p_off : p_off + args.packs_per_step].astype(np.int64)
            sm = msk_np[p_off : p_off + args.packs_per_step].copy()
            sm[:, 0] = 0
            slb = np.where(sm == 1, si, -100)
            denom = float(max(1, int((slb[:, 1:] != -100).sum())))
            opt.zero_grad(set_to_none=True)
            la = torch.zeros((), dtype=torch.float32, device=dev)
            ca = torch.zeros((), dtype=torch.float32, device=dev)
            for i0 in range(0, args.packs_per_step, args.micro_bs):
                sl = slice(i0, i0 + args.micro_bs)
                ls, cs = model.forward_loss(torch.from_numpy(si[sl]).to(dev), torch.from_numpy(slb[sl]).to(dev))
                (ls / denom).backward()
                la += ls.detach()
                ca += cs.detach()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            p_off += args.packs_per_step
            pos_seen += args.packs_per_step * S
            sup_seen += int(round(ca.item()))
            nll = float((la / ca.clamp(min=1.0)).item())
            assert math.isfinite(nll), f"Non-finite NLL at step {step}"
            if step <= 4 or step % 25 == 0:
                el = time.time() - t0
                print(f"[{args.stage_name}] s{s_idx:02d} step {step:5d} nll={nll:.4f} gn={gn:.3f} lr={cur_lr:.2e} pos/s={pos_seen/el:,.0f} sup/s={sup_seen/el:,.0f} upd={opt.last_diag}", flush=True)
                log.append({"step": step, "shard": s_idx, "nll": round(nll, 4), "gnorm": round(gn, 4), "lr": cur_lr, "upd": dict(opt.last_diag)})
            if args.bank_every_steps > 0 and step % args.bank_every_steps == 0:
                _bank(f"step{step:05d}", save_opt=True)
        del ids_np, msk_np
        gc.collect()
        ip.unlink(missing_ok=True)
        mp.unlink(missing_ok=True)
        s_idx += 1
        p_off = 0

    final_cur = _bank(f"final_step{step:05d}", save_opt=True)
    rec = {"stage": args.stage_name, "dataset": args.dataset_repo, "steps_end": step, "pos_seen": pos_seen, "sup_seen": sup_seen, "wall_s": round(time.time() - t0, 1), "final": final_cur, "log": log}
    rp = out / f"{args.stage_name}_receipt.json"
    rp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    api.upload_file(path_or_fileobj=str(rp), path_in_repo=f"{args.hf_bank_prefix}/{rp.name}", repo_id=args.hf_bank_repo, repo_type="model", commit_message=f"Receipt {args.stage_name}")
    print(f"=== [{args.stage_name}] DONE pos={pos_seen:,} sup={sup_seen:,} wall={rec['wall_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
