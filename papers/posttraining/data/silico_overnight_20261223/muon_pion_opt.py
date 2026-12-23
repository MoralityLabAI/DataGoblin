"""Hybrid Muon (SFT / Distillation) & Per-Head Pion (RLVR) Optimizers for Aleph-A-1B.

Implements:
  - Standard 5-step quintic Newton-Schulz orthogonalization (`newton_schulz_muon5`)
  - Pion high-pass Newton-Schulz orthogonalization (Fan et al., 2026) with monotone
    promotion stage (`kp` steps) + cubic suppression stage (`total_steps - kp` steps)
  - GQA-aware per-head reshaping for `q/o` (`num_q_heads=16`) and `kp/v` (`num_kv_heads=4`)
  - Moonlight RMS-matching (`0.2 * sqrt(max(eff_m, eff_n))`) using the orthogonalized
    block dimensions so LR and decoupled WD align cleanly with the AdamW fallback group
  - Exact Kahan-compensated BF16 parameter updates (`bf16_kahan=True`) so small SFT/RLVR
    learning rates (`1e-6`..`2e-5`) never underflow in BF16 on TPU V5E1 (16 GiB HBM),
    while saving 1 full state tensor per 2D hidden matrix vs. KahanBF16AdamW (m+v+c -> m+c)
  - Per-layer-type effective update ratio diagnostics (`||upd||_F / sqrt(numel)`)
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch


@torch.no_grad()
def newton_schulz_muon5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Standard Muon quintic Newton-Schulz (a=3.4445, b=-4.7750, c=2.0315). Supports 2D and 3D."""
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor, got {G.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype=compute_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


@torch.no_grad()
def high_pass_newton_schulz(
    G: torch.Tensor,
    kp: int = 1,
    total_steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pion high-pass Newton-Schulz orthogonalization (Fan et al., 2026).

    Supports 2D tensors `(m, n)` and batched 3D per-head tensors `(H, m, n)`.
      - Stage 1 (`kp` steps): promotion `f_p(s) = 1.875*s - 1.25*s^3 + 0.375*s^5`
      - Stage 2 (`total_steps - kp` steps): suppression `f_s(s) = 2.5*s^3 - 1.5*s^5`
    """
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor, got {G.shape}"
    assert 0 <= kp <= total_steps

    X = G.to(dtype=compute_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)

    for _ in range(kp):
        A = X @ X.mT
        B = -1.25 * A + 0.375 * (A @ A)
        X = 1.875 * X + B @ X

    for _ in range(total_steps - kp):
        A = X @ X.mT
        B = 2.5 * A - 1.5 * (A @ A)
        X = B @ X

    if transposed:
        X = X.mT
    return X


def _orthogonalize_param_update(
    buf: torch.Tensor,
    *,
    mode: str,
    kp: int,
    ns_steps: int,
    num_heads: Optional[int],
    head_dim_axis: int,
    rms_match: float,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, float]:
    """Compute orthogonalized update direction and Moonlight RMS scaling factor."""
    use_pion = mode == "pion"
    if num_heads is not None and num_heads > 1:
        if head_dim_axis == 0:
            m_tot, n = buf.shape
            h_buf = buf.view(num_heads, m_tot // num_heads, n)
            raw = (
                high_pass_newton_schulz(h_buf, kp=kp, total_steps=ns_steps, compute_dtype=compute_dtype)
                if use_pion
                else newton_schulz_muon5(h_buf, steps=ns_steps, compute_dtype=compute_dtype)
            )
            upd = raw.reshape(m_tot, n)
            eff_m, eff_n = m_tot // num_heads, n
        else:
            m, n_tot = buf.shape
            h_buf = buf.view(m, num_heads, n_tot // num_heads).transpose(0, 1).contiguous()
            raw = (
                high_pass_newton_schulz(h_buf, kp=kp, total_steps=ns_steps, compute_dtype=compute_dtype)
                if use_pion
                else newton_schulz_muon5(h_buf, steps=ns_steps, compute_dtype=compute_dtype)
            )
            upd = raw.transpose(0, 1).reshape(m, n_tot)
            eff_m, eff_n = m, n_tot // num_heads
    else:
        upd = (
            high_pass_newton_schulz(buf, kp=kp, total_steps=ns_steps, compute_dtype=compute_dtype)
            if use_pion
            else newton_schulz_muon5(buf, steps=ns_steps, compute_dtype=compute_dtype)
        )
        eff_m, eff_n = buf.shape

    scale = rms_match * math.sqrt(max(eff_m, eff_n)) if rms_match > 0 else 1.0
    return upd, scale


def aleph_param_routing(
    named_params: Iterable[tuple[str, torch.Tensor]],
    *,
    num_q_heads: int = 16,
    num_kv_heads: int = 4,
    per_head_attn: bool = False,
) -> tuple[list[dict], list[torch.Tensor], list[torch.Tensor]]:
    """Route Aleph-A-1B parameters into (muon_specs, adam_decay, adam_no_decay).

    - 2D hidden matrices (`blocks.*.q/kp/v/o/gate/up/down`) -> Muon / Pion
    - `embed`, `norm`, `blocks.*.n1/n2`, and any 1D/bias -> AdamW fallback
    """
    muon_specs: list[dict] = []
    adam_decay: list[torch.Tensor] = []
    adam_no_decay: list[torch.Tensor] = []

    for name, p in named_params:
        if p.ndim < 2 or name in ("norm",) or name.endswith(".n1") or name.endswith(".n2"):
            adam_no_decay.append(p)
        elif name == "embed" or name.startswith("embed.") or name.startswith("lm_head"):
            adam_decay.append(p)
        elif p.ndim == 2:
            leaf = name.rsplit(".", 1)[-1]
            nh: Optional[int] = None
            axis = 0
            if per_head_attn:
                if leaf == "q":
                    nh, axis = num_q_heads, 0
                elif leaf in ("kp", "k", "v"):
                    nh, axis = num_kv_heads, 0
                elif leaf == "o":
                    nh, axis = num_q_heads, 1
            muon_specs.append({"param": p, "name": name, "layer_type": leaf, "num_heads": nh, "head_dim_axis": axis})
        else:
            adam_decay.append(p)

    return muon_specs, adam_decay, adam_no_decay


class HybridMuonPionAdamW(torch.optim.Optimizer):
    """Unified Hybrid Muon / Per-Head Pion + Kahan-BF16 AdamW optimizer.

    Parameter group keys:
      - `kind="muon"` (or `"pion"`): 2D hidden matrices with `meta` dicts per param
      - `kind="adamw"`: embeddings, LM head, norms, 1D params (Kahan-compensated BF16 AdamW)
    """

    def __init__(
        self,
        muon_specs: list[dict],
        adam_decay: list[torch.Tensor],
        adam_no_decay: list[torch.Tensor],
        *,
        mode: str = "hybrid_muon",
        lr: float = 2e-5,
        adam_lr: Optional[float] = None,
        muon_beta: float = 0.95,
        nesterov: bool = True,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.01,
        rms_match: float = 0.2,
        kp: int = 1,
        ns_steps: int = 5,
        ns_dtype: Optional[torch.dtype] = None,
        kahan_bf16: bool = True,
    ) -> None:
        assert mode in ("hybrid_muon", "pion"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.rms_match = float(rms_match)
        self.kp = int(kp)
        self.ns_steps = int(ns_steps)
        self.kahan_bf16 = bool(kahan_bf16)
        self.ns_dtype = ns_dtype if ns_dtype is not None else (torch.float32 if mode == "pion" else torch.bfloat16)
        self.last_diag: dict[str, float] = {}

        muon_lr = float(lr)
        a_lr = float(lr if adam_lr is None else adam_lr)
        muon_params = [s["param"] for s in muon_specs]
        groups = [
            {
                "kind": "pion" if mode == "pion" else "muon",
                "params": muon_params,
                "meta": [{k: v for k, v in s.items() if k != "param"} for s in muon_specs],
                "lr": muon_lr,
                "initial_lr": muon_lr,
                "beta": float(muon_beta),
                "nesterov": bool(nesterov),
                "weight_decay": float(weight_decay),
            },
            {
                "kind": "adamw",
                "params": list(adam_decay),
                "lr": a_lr,
                "initial_lr": a_lr,
                "betas": adam_betas,
                "eps": float(adam_eps),
                "weight_decay": float(weight_decay),
            },
            {
                "kind": "adamw",
                "params": list(adam_no_decay),
                "lr": a_lr,
                "initial_lr": a_lr,
                "betas": adam_betas,
                "eps": float(adam_eps),
                "weight_decay": 0.0,
            },
        ]
        defaults = dict(lr=muon_lr, weight_decay=float(weight_decay))
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        diag_sums: dict[str, list[float]] = {}
        for group in self.param_groups:
            kind = group["kind"]
            lr = group["lr"]
            wd = group["weight_decay"]

            if kind in ("muon", "pion"):
                beta = group["beta"]
                nesterov = group["nesterov"]
                metas = group["meta"]
                for p, meta in zip(group["params"], metas):
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.bfloat16)
                        if self.kahan_bf16 and p.dtype == torch.bfloat16:
                            st["kahan_c"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st["step"] += 1
                    m = st["momentum_buffer"].float()
                    m.mul_(beta).add_(g, alpha=1.0 - beta)
                    st["momentum_buffer"].copy_(m.to(torch.bfloat16))
                    # Nesterov momentum lookahead
                    buf = g.mul(1.0 - beta).add(m, alpha=beta) if nesterov else m

                    upd, scale = _orthogonalize_param_update(
                        buf,
                        mode=kind,
                        kp=self.kp,
                        ns_steps=self.ns_steps,
                        num_heads=meta.get("num_heads"),
                        head_dim_axis=meta.get("head_dim_axis", 0),
                        rms_match=self.rms_match,
                        compute_dtype=self.ns_dtype,
                    )
                    upd_f = upd.float()
                    lt = meta.get("layer_type", "other")
                    ratio = float(upd_f.norm().item() / math.sqrt(max(1, upd_f.numel())))
                    diag_sums.setdefault(lt, []).append(ratio)

                    if self.kahan_bf16 and p.dtype == torch.bfloat16:
                        pf = p.float()
                        c = st["kahan_c"].float()
                        delta = -lr * (scale * upd_f + wd * pf)
                        y = delta - c
                        t = (pf + y).to(torch.bfloat16)
                        new_c = (t.float() - pf) - y
                        p.copy_(t)
                        st["kahan_c"].copy_(new_c.to(torch.bfloat16))
                    else:
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(upd_f.to(dtype=p.dtype), alpha=-lr * scale)
                    p.grad = None
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                        if self.kahan_bf16 and p.dtype == torch.bfloat16:
                            st["kahan_c"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st["step"] += 1
                    step = st["step"]
                    m = st["exp_avg"].float()
                    v = st["exp_avg_sq"].float()
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    m_hat = m / (1.0 - beta1 ** step)
                    v_hat = v / (1.0 - beta2 ** step)

                    if self.kahan_bf16 and p.dtype == torch.bfloat16:
                        pf = p.float()
                        c = st["kahan_c"].float()
                        delta = -lr * (m_hat / (v_hat.sqrt() + eps) + wd * pf)
                        y = delta - c
                        t = (pf + y).to(torch.bfloat16)
                        new_c = (t.float() - pf) - y
                        p.copy_(t)
                        st["kahan_c"].copy_(new_c.to(torch.bfloat16))
                    else:
                        pf = p.float()
                        pf.add_(-lr * (m_hat / (v_hat.sqrt() + eps) + wd * pf))
                        p.copy_(pf.to(dtype=p.dtype))
                    st["exp_avg"].copy_(m.to(torch.bfloat16))
                    st["exp_avg_sq"].copy_(v.to(torch.bfloat16))
                    p.grad = None

        self.last_diag = {k: round(sum(vs) / len(vs), 5) for k, vs in sorted(diag_sums.items())}
        return loss
