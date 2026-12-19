"""DG-GP-02 Stage 0: Pre-Training Architecture, Hash, Merge Parity, and Coda Isolation Proof."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.goblin_persona.coda_experiment import (  # noqa: E402
    ALEPH_CODA_BLOCKS,
    ALEPH_PROJ_KEYS,
    ALEPH_SCHEDULE_R2,
    compute_matched_lora_ranks,
    map_physical_to_visits,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_merged_armA_native(native_bf16: Path, armA_lora: Path, out_merged: Path) -> dict:
    out_merged.parent.mkdir(parents=True, exist_ok=True)
    base_sd = load_file(str(native_bf16), device="cpu")
    lora_sd = load_file(str(armA_lora), device="cpu")
    armA_rank = int(lora_sd["s0_q.A"].shape[0])
    armA_scale = 2.0

    merged_sd = {k: v.clone() for k, v in base_sd.items()}
    sp_delta = lora_sd["special_embed_delta"]
    n_sp = int(sp_delta.shape[0])
    emb_f = merged_sd["embed.weight"].float()
    emb_f[:n_sp] = emb_f[:n_sp] + sp_delta.float()
    merged_sd["embed.weight"] = emb_f.to(torch.bfloat16).contiguous()

    merged_proj_count = 0
    for blk_idx in range(14):
        for pk in ALEPH_PROJ_KEYS:
            w_key = f"blocks.{blk_idx}.{pk}.weight"
            w_f = merged_sd[w_key].float()
            delta_f = (lora_sd[f"s{blk_idx}_{pk}.B"].float() @ lora_sd[f"s{blk_idx}_{pk}.A"].float()) * armA_scale
            merged_sd[w_key] = (w_f + delta_f).to(torch.bfloat16).contiguous()
            merged_proj_count += 1

    save_file(merged_sd, str(out_merged), metadata={"format": "pt"})
    per_block_units = {
        f"blocks.{b}": sum(
            int(merged_sd[f"blocks.{b}.{pk}.weight"].shape[0]) + int(merged_sd[f"blocks.{b}.{pk}.weight"].shape[1])
            for pk in ALEPH_PROJ_KEYS
        )
        for b in range(14)
    }
    return {
        "armA_lora_rank": armA_rank,
        "armA_lora_scale": armA_scale,
        "armA_special_embed_rows_merged": n_sp,
        "merged_block_projections": merged_proj_count,
        "merged_native_tensor_count": len(merged_sd),
        "merged_native_bytes": out_merged.stat().st_size,
        "merged_native_sha256": sha256_file(out_merged),
        "per_block_unit_lora_params_rank1": per_block_units,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Aleph-A-1B native looped architecture and coda isolation")
    ap.add_argument("--native-bf16", type=Path, required=True)
    ap.add_argument("--armA-lora", type=Path, required=True)
    ap.add_argument("--armA-gguf", type=Path, required=True)
    ap.add_argument("--bpd-gym-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--whole-rank", type=int, default=12)
    args = ap.parse_args()

    sys.path.insert(0, str(args.bpd_gym_dir))
    from bpd_aleph_model import BPDAlephA1B

    merged_out = args.out_dir / "aleph_armA_merged_native_bf16.safetensors"
    hashes = {
        "native_bf16_file": args.native_bf16.name,
        "native_bf16_sha256": sha256_file(args.native_bf16),
        "armA_lora_file": args.armA_lora.name,
        "armA_lora_sha256": sha256_file(args.armA_lora),
        "armA_gguf_file": args.armA_gguf.name,
        "armA_gguf_sha256": sha256_file(args.armA_gguf),
    }
    merge_info = build_merged_armA_native(args.native_bf16, args.armA_lora, merged_out)
    spec = compute_matched_lora_ranks(whole_rank=args.whole_rank, alpha_mult=2.0)
    visit_map = map_physical_to_visits(ALEPH_SCHEDULE_R2)

    device = torch.device("cpu")
    whole_rank_map = {(b, pk): spec.whole_rank for b in range(14) for pk in ALEPH_PROJ_KEYS}
    coda_rank_map = {
        (b, pk): (spec.coda_rank if b in ALEPH_CODA_BLOCKS else 0) for b in range(14) for pk in ALEPH_PROJ_KEYS
    }

    m_whole = BPDAlephA1B(
        merged_out,
        device,
        decouple_visits=False,
        default_rank=0,
        alpha_mult=2.0,
        rank_map=whole_rank_map,
        grad_checkpoint=False,
        train_special_embeds=0,
        max_seq_len=256,
    )
    m_coda = BPDAlephA1B(
        merged_out,
        device,
        decouple_visits=False,
        default_rank=0,
        alpha_mult=2.0,
        rank_map=coda_rank_map,
        grad_checkpoint=False,
        train_special_embeds=0,
        max_seq_len=256,
    )

    whole_trainable = [(n, list(p.shape), p.numel()) for n, p in m_whole.named_parameters() if p.requires_grad]
    coda_trainable = [(n, list(p.shape), p.numel()) for n, p in m_coda.named_parameters() if p.requires_grad]
    assert sum(x[2] for x in whole_trainable) == spec.whole_trainable_params
    assert sum(x[2] for x in coda_trainable) == spec.coda_trainable_params

    torch.manual_seed(17)
    with torch.no_grad():
        for lora in m_coda.loras.values():
            lora.B.normal_(mean=0.0, std=0.02)

    invocations: list[tuple[int, int, str]] = []
    orig_visit_fn, orig_lin = m_coda._visit_fn, m_coda._lin
    cur_visit = [-1]

    def traced_visit_fn(x, step_idx, blk_idx, cos, sin):
        cur_visit[0] = step_idx
        return orig_visit_fn(x, step_idx, blk_idx, cos, sin)

    def traced_lin(x, blk_idx, slot, pk):
        if m_coda.lora_enabled and f"s{slot}_{pk}" in m_coda.loras:
            invocations.append((cur_visit[0], blk_idx, f"s{slot}_{pk}"))
        return orig_lin(x, blk_idx, slot, pk)

    m_coda._visit_fn = traced_visit_fn  # type: ignore[method-assign]
    m_coda._lin = traced_lin  # type: ignore[method-assign]
    test_ids = torch.tensor([[1, 42, 108, 314, 512, 777, 2]], dtype=torch.long, device=device)

    with torch.no_grad():
        m_coda.lora_enabled = False
        x_ref, p1_ref, p2_ref = m_coda.forward_hidden(test_ids, return_visit_anchors=True)
        lg_ref = m_coda.project_logits(x_ref)
        invocations.clear()
        m_coda.lora_enabled = True
        x_coda, p1_coda, p2_coda = m_coda.forward_hidden(test_ids, return_visit_anchors=True)
        lg_coda = m_coda.project_logits(x_coda)

    early = [inv for inv in invocations if inv[0] <= 20]
    coda_inv = [inv for inv in invocations if inv[0] >= 21]
    p1_diff = float((p1_coda - p1_ref).abs().max().item())
    p2_diff = float((p2_coda - p2_ref).abs().max().item())
    logit_diff = float((lg_coda - lg_ref).abs().max().item())
    assert len(early) == 0 and len(coda_inv) == 21 and p1_diff == 0.0 and p2_diff == 0.0 and logit_diff > 0.0

    m_coda.train()
    labels = test_ids.clone()
    labels[:, :3] = -100
    m_coda.forward_loss(test_ids, labels).backward()
    non_coda_grads = [
        n
        for n, p in m_coda.named_parameters()
        if p.grad is not None and not n.startswith(("loras.s11_", "loras.s12_", "loras.s13_"))
    ]
    coda_nz_grads = [
        n for n, p in m_coda.named_parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0
    ]
    assert len(non_coda_grads) == 0 and len(coda_nz_grads) == len(coda_trainable)

    # Also verify unmerged base + Arm A LoRA parity vs merged native checkpoint
    m_unmerged = BPDAlephA1B(
        args.native_bf16,
        device,
        decouple_visits=False,
        default_rank=32,
        alpha_mult=2.0,
        grad_checkpoint=False,
        train_special_embeds=16,
        max_seq_len=256,
    )
    armA_sd = load_file(str(args.armA_lora), device="cpu")
    with torch.no_grad():
        m_unmerged.special_embed_delta.copy_(armA_sd["special_embed_delta"].to(torch.bfloat16))
        m_unmerged.loras.load_state_dict(
            {k: v.to(torch.bfloat16) for k, v in armA_sd.items() if k != "special_embed_delta"}, strict=True
        )
        lg_unm = m_unmerged.project_logits(m_unmerged.forward_hidden(test_ids)).float()
        m_whole.lora_enabled = False
        lg_mrg = m_whole.project_logits(m_whole.forward_hidden(test_ids)).float()
        merge_cos = float(F.cosine_similarity(lg_unm.flatten(), lg_mrg.flatten(), dim=0).item())
        merge_top1 = bool(torch.equal(lg_unm.argmax(dim=-1), lg_mrg.argmax(dim=-1)))
    assert merge_top1 and merge_cos > 0.999

    receipt = {
        "schema_version": "datagoblin.dg_gp_02.intervention_verification.v1",
        "architecture": "native_looped_aleph_a_1b_14_physical_blocks_24_visits",
        "is_unrolled_core": False,
        "has_independent_non_looped_coda": True,
        "source_checkpoints": hashes,
        "merged_armA_native": merge_info,
        "armA_merge_parity": {"top1_token_exact_match": merge_top1, "logit_cosine_similarity": round(merge_cos, 8)},
        "schedule_r2": list(ALEPH_SCHEDULE_R2),
        "physical_to_visit_map": visit_map,
        "matched_lora_spec": spec.to_jsonable(),
        "arm_parameter_matching": {
            "whole_stack": {
                "trainable_tensor_count": len(whole_trainable),
                "trainable_params": spec.whole_trainable_params,
                "trainable_modules": [{"name": n, "shape": s, "numel": c} for n, s, c in whole_trainable],
            },
            "coda_only": {
                "trainable_tensor_count": len(coda_trainable),
                "trainable_params": spec.coda_trainable_params,
                "trainable_modules": [{"name": n, "shape": s, "numel": c} for n, s, c in coda_trainable],
            },
        },
        "coda_isolation_proof": {
            "coda_invocations_on_visits_0_to_20": 0,
            "coda_invocations_on_visits_21_to_23": len(coda_inv),
            "pass1_end_visit10_max_abs_diff": p1_diff,
            "pass2_end_visit20_max_abs_diff": p2_diff,
            "output_logits_max_abs_diff": round(logit_diff, 6),
            "non_coda_grad_tensor_count": 0,
            "coda_nonzero_grad_tensor_count": len(coda_nz_grads),
            "proof_passed": True,
        },
    }
    (args.out_dir / "intervention_verification.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("VERIFIED:", json.dumps(receipt["coda_isolation_proof"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
