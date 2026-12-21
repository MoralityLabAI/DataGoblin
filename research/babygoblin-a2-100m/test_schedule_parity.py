"""Local CPU unit tests for BabyGoblin Direct vs A2 schedule trace, math parity, and llama24 unroll order."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from export_llama24 import build_llama24_state_dict, permute_interleaved_to_half_split  # noqa: E402
from schedule_spec import A2_ORDER, DIRECT_ORDER, LSA_WORDS, get_schedule  # noqa: E402
from train_a2_stage100m import forward_loss_scheduled, load_pinned_modules, run_schedule_trace_check  # noqa: E402

import os

PINNED_ROOT = Path(os.environ.get("BABYGOBLIN_PINNED_ROOT", str(HERE.parents[1])))


def _manual_llama_half_split_forward(sd: dict[str, torch.Tensor], ids: torch.Tensor, *, n_heads: int, n_kv: int, head_dim: int) -> torch.Tensor:
    b, t = ids.shape
    eps = torch.finfo(torch.float32).eps
    h = F.embedding(ids, sd["model.embed_tokens.weight"].float())

    def rms(x, w):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float()

    def rope_half(x):
        pos = torch.arange(t, dtype=torch.float32)[:, None]
        freq = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        phase = pos * freq
        c = torch.cat([phase.cos(), phase.cos()], dim=-1)[None, None]
        s = torch.cat([phase.sin(), phase.sin()], dim=-1)[None, None]
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * c + rot * s

    for i in range(24):
        p = f"model.layers.{i}"
        z = rms(h, sd[f"{p}.input_layernorm.weight"])
        q = rope_half(F.linear(z, sd[f"{p}.self_attn.q_proj.weight"].float()).view(b, t, n_heads, head_dim).transpose(1, 2))
        k = rope_half(F.linear(z, sd[f"{p}.self_attn.k_proj.weight"].float()).view(b, t, n_kv, head_dim).transpose(1, 2))
        v = F.linear(z, sd[f"{p}.self_attn.v_proj.weight"].float()).view(b, t, n_kv, head_dim).transpose(1, 2)
        k = k.repeat_interleave(n_heads // n_kv, dim=1)
        v = v.repeat_interleave(n_heads // n_kv, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, -1)
        h = h + F.linear(a, sd[f"{p}.self_attn.o_proj.weight"].float())
        z = rms(h, sd[f"{p}.post_attention_layernorm.weight"])
        g = F.silu(F.linear(z, sd[f"{p}.mlp.gate_proj.weight"].float()))
        u = F.linear(z, sd[f"{p}.mlp.up_proj.weight"].float())
        h = h + F.linear(g * u, sd[f"{p}.mlp.down_proj.weight"].float())

    return F.linear(rms(h, sd["model.norm.weight"]), sd["model.embed_tokens.weight"].float())


def main() -> int:
    mods = load_pinned_modules(PINNED_ROOT)
    cx = mods["colab10m_xla"]
    rst = mods["restart"]

    # Mini Aleph with exact 14 physical blocks & 24 visits (d=32, 4Q/2KV, shell_ff=128 < core_ff=160)
    torch.manual_seed(137)
    net = rst.Aleph(32, 64, heads=4, kv=2, core_ff=160)
    # Give core blocks distinct random norms so direct vs a2 outputs are guaranteed distinct
    with torch.no_grad():
        for i in range(14):
            net.blocks[i].n1.weight.add_(0.05 * torch.randn_like(net.blocks[i].n1.weight))
            net.blocks[i].n2.weight.add_(0.05 * torch.randn_like(net.blocks[i].n2.weight))
            net.blocks[i].o.weight.mul_(0.5)
            net.blocks[i].down.weight.mul_(0.5)

    # 1. Exact schedule trace verification for both direct and a2
    tr_d = run_schedule_trace_check(net, "direct", mods, torch.device("cpu"), use_sdpa=False)
    tr_a = run_schedule_trace_check(net, "a2", mods, torch.device("cpu"), use_sdpa=False)
    assert tr_d["actual_order"] == list(DIRECT_ORDER)
    assert tr_a["actual_order"] == list(A2_ORDER)
    assert tr_d["total_visits"] == tr_a["total_visits"] == 24
    assert tr_d["core_visits"] == tr_a["core_visits"] == 20
    assert tr_d["visit_distances"] == {str(i): 10 for i in range(1, 11)}
    assert tr_a["visit_distances"] == {str(i): 5 for i in range(1, 11)}
    assert tr_d["shared_weight_identity_verified"] and tr_a["shared_weight_identity_verified"]

    # 2. Exact bit-for-bit parity of scheduled "direct" vs untouched c47d40dc colab10m_xla.logits
    ids = torch.randint(0, 64, (1, 16), dtype=torch.long)
    pos = torch.arange(16, dtype=torch.long)[None]
    seg = torch.zeros((1, 16), dtype=torch.long)
    y = ids.clone()
    y[0, :3] = -100

    with torch.no_grad():
        ref_z = cx.logits(net, ids, pos, seg, torch.float32, remat=False)
        ref_loss = cx.loss_sum(ref_z, y)
        sched_d_loss = forward_loss_scheduled(net, ids, pos, seg, y, "direct", mods, dtype=torch.float32, remat=False, use_sdpa=False)
        sched_d_sdpa = forward_loss_scheduled(net, ids, pos, seg, y, "direct", mods, dtype=torch.float32, remat=False, use_sdpa=True)
        sched_a_loss = forward_loss_scheduled(net, ids, pos, seg, y, "a2", mods, dtype=torch.float32, remat=False, use_sdpa=True)

    diff_exact = abs(float(ref_loss - sched_d_loss))
    diff_sdpa = abs(float(ref_loss - sched_d_sdpa))
    diff_a2 = abs(float(sched_d_sdpa - sched_a_loss))
    assert diff_exact == 0.0, f"direct non-SDPA mismatch: {diff_exact}"
    assert diff_sdpa < 1e-4, f"direct SDPA mismatch: {diff_sdpa}"
    assert diff_a2 > 1e-4, f"expected A2 != Direct on non-trivial weights, got {diff_a2}"

    # 3. Verify llama24 unroll order & RoPE permutation parity for BOTH direct and a2!
    native_sd = {k: v.detach().float().clone() for k, v in net.state_dict().items()}
    for name in ("direct", "a2"):
        l24_sd = build_llama24_state_dict(native_sd, name, n_heads=4, n_kv_heads=2, head_dim=8, core_ff=160, dtype=torch.float32)
        z_l24 = _manual_llama_half_split_forward(l24_sd, ids, n_heads=4, n_kv=2, head_dim=8)
        # Compare against native Aleph loss using the exact same schedule
        with torch.no_grad():
            loss_nat = forward_loss_scheduled(net, ids, pos, seg, y, name, mods, dtype=torch.float32, remat=False, use_sdpa=True)
            loss_l24 = cx.loss_sum(z_l24, y)
        ldiff = abs(float(loss_nat - loss_l24))
        assert ldiff < 1e-4, f"llama24 unroll parity failed for {name}: {ldiff}"
        print(f"[PASS] llama24 export parity ({name}, {LSA_WORDS[name]}): |dloss|={ldiff:.2e}")

    print(f"[PASS] direct exact parity |dloss|={diff_exact:.2e}, sdpa parity |dloss|={diff_sdpa:.2e}, |A2-Direct|={diff_a2:.6f}")
    print(f"[PASS] trace direct sha256={tr_d['trace_sha256'][:16]}  a2 sha256={tr_a['trace_sha256'][:16]}")
    print(json.dumps({"direct_trace": tr_d, "a2_trace": tr_a}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
