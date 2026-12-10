"""Stages E & G: Isolated real-weight Aleph-100M LoRA student fitting (Arms A-G) and compactification."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from Agonist.cpu_runner.engine import AlephCPU, Config, rms, rotary_table
from datagoblin.training_gym.rlt_gym.tasks import load_suite

from .tasks_split import format_base_prompt, format_candidate, format_refinement_prompt

ALEPH_SOURCE_SHA256 = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"


def _load_response_kl(repo_root: Path):
    spec = importlib.util.spec_from_file_location(
        "rsi02_response_kl", repo_root / "training" / "rlt_gym" / "rsi02" / "response_kl.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.response_kl


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LoRALinear(nn.Module):
    """Rank-r FP32 LoRA adapter over a frozen BF16 base nn.Linear (zero-initialized B -> exact step-0 parity)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base.weight
        base_out = F.linear(x.to(w.dtype), w)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return base_out + delta.to(w.dtype)


class LoRABlockWrapper(nn.Module):
    """Differentiable Aleph block wrapper using LoRALinear projections."""

    def __init__(self, block: nn.Module, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.h = block.h
        self.kv = block.kv
        self.k = block.k
        self.n1 = block.n1
        self.n2 = block.n2
        for p in self.n1.parameters():
            p.requires_grad_(False)
        for p in self.n2.parameters():
            p.requires_grad_(False)
        self.q = LoRALinear(block.q, rank=rank, alpha=alpha)
        self.kp = LoRALinear(block.kp, rank=rank, alpha=alpha)
        self.v = LoRALinear(block.v, rank=rank, alpha=alpha)
        self.o = LoRALinear(block.o, rank=rank, alpha=alpha)
        self.up = LoRALinear(block.up, rank=rank, alpha=alpha)
        self.gate = LoRALinear(block.gate, rank=rank, alpha=alpha)
        self.down = LoRALinear(block.down, rank=rank, alpha=alpha)

    def forward(self, x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        from Agonist.cpu_runner.engine import rope

        b, t, d = x.shape
        z = rms(x, self.n1)
        q = rope(self.q(z).view(b, t, self.h, self.k).transpose(1, 2), table)
        k = rope(self.kp(z).view(b, t, self.kv, self.k).transpose(1, 2), table)
        v = self.v(z).view(b, t, self.kv, self.k).transpose(1, 2)
        k_exp = k.repeat_interleave(self.h // self.kv, dim=1)
        v_exp = v.repeat_interleave(self.h // self.kv, dim=1)
        a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d)).float()
        z = rms(x, self.n2)
        return x + self.down(F.silu(self.gate(z)) * self.up(z)).float()


class CodaPEFTStudent(nn.Module):
    """Exact Aleph-100M answer-coda LoRA module (blocks 11, 12, 13 + final RMSNorm + tied embed)."""

    def __init__(self, base_model: AlephCPU, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.cfg = base_model.cfg
        self.coda_blocks = nn.ModuleList(
            [LoRABlockWrapper(base_model.blocks[i], rank=rank, alpha=alpha) for i in (11, 12, 13)]
        )
        self.norm = nn.RMSNorm(self.cfg.width, device="cpu")
        self.norm.weight.data.copy_(base_model.norm.weight.data.float())
        self.norm.weight.requires_grad_(True)
        # Share frozen BF16 tied embedding matrix without duplicating memory
        self.embed_weight = base_model.embed.weight
        self.embed_weight.requires_grad_(False)

    def forward_from_h21(self, h21: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """Run exact blocks 11->12->13 + norm + tied lm_head from cached visit-21 hidden states."""
        x = h21.float()
        t = x.shape[1]
        table = rotary_table(self.cfg.width // self.cfg.heads, 0, t)
        for blk in self.coda_blocks:
            x = blk(x, table)
        h_out = rms(x, self.norm)
        if positions is not None:
            # Slice only active response-prediction positions before 49,152-way lm_head
            h_out = h_out[:, positions, :]
        return F.linear(h_out.to(self.embed_weight.dtype), self.embed_weight).float()

    def trainable_params(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def reset_adapters(self, init_state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, param in self.named_parameters():
                if param.requires_grad:
                    param.copy_(init_state[name])


def load_isolated_aleph_bf16(native_path: Path, expected_sha256: str) -> AlephCPU:
    """Stream-load real native Aleph-100M safetensors tensor-by-tensor into BF16 (~2.0 GiB peak RAM)."""
    actual_sha = file_sha256(native_path)
    if actual_sha != expected_sha256.lower():
        raise ValueError(f"native checkpoint SHA256 mismatch: {actual_sha} != {expected_sha256}")
    cfg = Config.aleph_1b()
    model = AlephCPU(cfg, device="meta")
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(native_path), framework="pt", device="cpu") as f:
        for key in f.keys():  # noqa: SIM118
            t = f.get_tensor(key)
            # Keep RMSNorm weights in FP32; cast Linear/Embedding weights immediately to BF16
            if key.endswith(".n1.weight") or key.endswith(".n2.weight") or key == "norm.weight":
                state[key] = t.float()
            else:
                state[key] = t.to(dtype=torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval().requires_grad_(False)
    return model


@torch.inference_mode()
def run_frozen_core_h21(model: AlephCPU, ids: torch.Tensor) -> torch.Tensor:
    """Exact frozen visits 0..20 (block 0 + blocks 1..10 twice), returning exact FP32 residual h21."""
    x = model.embed(ids).float()
    table = rotary_table(model.cfg.width // model.cfg.heads, 0, ids.shape[1])
    for p in (0, *range(1, 11), *range(1, 11)):
        x = model.blocks[p](x, 0, table)
    return x


def _encode_pair(tok: Tokenizer, prompt: str, response: str, max_prompt: int = 64) -> tuple[list[int], int]:
    p_ids = tok.encode(prompt).ids
    if len(p_ids) > max_prompt:
        p_ids = p_ids[-max_prompt:]
    r_ids = tok.encode(response).ids
    if not r_ids:
        r_ids = [0]
    return p_ids + r_ids, len(p_ids)


@torch.inference_mode()
def run_frozen_core_batch(model: AlephCPU, seqs: list[list[int]], pad_id: int = 0) -> list[torch.Tensor]:
    """Causal right-padded batched frozen-core h21 stored in BF16 (~3x faster, half RAM)."""
    max_t = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_t), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    h21_all = run_frozen_core_h21(model, ids).to(torch.bfloat16)
    return [h21_all[i : i + 1, : len(s)].clone() for i, s in enumerate(seqs)]


def _pack_response_logits_for_kl(
    coda: CodaPEFTStudent,
    h21: torch.Tensor,
    seq_ids: list[int],
    p_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce [1, L_resp+1, V] logits and [1, L_resp+1] labels compatible with PR #189 response_kl.

    Position 0 carries label -100 and its logit predicts response token 0 (from causal position p_len-1).
    Positions 1..L_resp carry exact response token IDs. This matches full-sequence shifted response_kl
    bit-for-bit while avoiding wasted lm_head projections over prompt tokens!
    """
    r_len = len(seq_ids) - p_len
    pred_positions = torch.arange(p_len - 1, p_len - 1 + r_len, dtype=torch.long)
    # Add 1 trailing dummy slot so response_kl's s[:-1][sm] selects exact pred_positions[0..r_len-1]
    logits_resp = coda.forward_from_h21(h21, positions=pred_positions)  # [1, r_len, V]
    pad_slot = torch.zeros((1, 1, logits_resp.shape[-1]), dtype=logits_resp.dtype)
    logits_packed = torch.cat([logits_resp, pad_slot], dim=1)  # [1, r_len + 1, V]
    labels = torch.full((1, r_len + 1), -100, dtype=torch.long)
    labels[0, 1:] = torch.tensor(seq_ids[p_len:], dtype=torch.long)
    return logits_packed, labels


def _response_ce_loss(logits_packed: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits_packed[:, :-1, :].reshape(-1, logits_packed.shape[-1]), labels[:, 1:].reshape(-1))


def evaluate_student_on_cal(
    coda: CodaPEFTStudent,
    cal_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a 1-attempt student across all 64 CAL roots using cached exact h21."""
    coda.eval()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    greedy_hits = 0
    expected_acc = 0.0
    mean_ent = 0.0
    per_root_probs: list[list[float]] = []

    with torch.inference_mode():
        for item in cal_items:
            scores = []
            for cand_cache in item["candidates"]:
                logits_p, labels = _pack_response_logits_for_kl(
                    coda, cand_cache["h21"], cand_cache["seq_ids"], cand_cache["p_len"]
                )
                lsm = F.log_softmax(logits_p[0, :-1].float(), dim=-1)
                tgt = labels[0, 1:]
                tok_lp = lsm.gather(1, tgt[:, None]).squeeze(1)
                scores.append(float(tok_lp.mean().item()))
            st = torch.tensor(scores, dtype=torch.float32)
            probs = F.softmax(st, dim=0)
            argmax_i = int(torch.argmax(st).item())
            gold_i = item["gold_idx"]
            greedy_hits += int(argmax_i == gold_i)
            expected_acc += float(probs[gold_i].item())
            mean_ent += float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
            per_root_probs.append([round(float(x), 6) for x in probs.tolist()])

    wall_s = time.perf_counter() - t_w0
    cpu_s = time.process_time() - t_c0
    n = len(cal_items)
    return {
        "roots": n,
        "greedy_acc": round(greedy_hits / n, 6),
        "expected_acc": round(expected_acc / n, 6),
        "mean_cand_entropy": round(mean_ent / n, 6),
        "eval_wall_s": round(wall_s, 4),
        "eval_cpu_s": round(cpu_s, 4),
        "per_root_probs": per_root_probs,
    }


def compute_stage_g_compactification(
    *,
    stage_b_summary: dict[str, Any],
    cal_records: list[dict[str, Any]],
    arm_evals: dict[str, dict[str, Any]],
    k06_resident_speedup: float = 1.5214,
) -> dict[str, Any]:
    """Stage G: Compactification analysis (1-attempt student vs 2x/4x/8x teacher + resident runtime savings)."""
    n = len(cal_records)
    # Build teacher target gold-prob distributions at compression factors k in {2, 4, 8}
    # For both free-running sequential teacher AND verifier-gated teacher!
    teacher_profiles: dict[str, dict[int, dict[str, Any]]] = {"free_running": {}, "verifier_gated": {}}
    base_d1_cpu = stage_b_summary["cal_summary"]["independent_single"]["total_cpu_s"]
    base_d1_wall = stage_b_summary["cal_summary"]["independent_single"]["total_wall_s"]
    base_d1_tokens = stage_b_summary["cal_summary"]["independent_single"]["total_tokens"]
    base_d1_visits = stage_b_summary["cal_summary"]["independent_single"]["total_visits"]

    for mode_key, proto_key in (("free_running", "sequential_prev_answer"), ("verifier_gated", "verifier_feedback")):
        for k in (2, 4, 8):
            idx = k - 1
            if mode_key == "free_running":
                gold_probs = [r["protocols"][proto_key]["markov_expected_by_d"][idx] for r in cal_records]
            else:
                gold_probs = []
                for r in cal_records:
                    p = r["protocols"]["single_attempt"]["gold_prob"]
                    rep = r["protocols"][proto_key]["repair_prob_given_wrong"]
                    for _ in range(k - 1):
                        p = p + (1.0 - p) * rep
                    gold_probs.append(p)
            greedy_acc = sum(r["protocols"][proto_key]["greedy_correct_by_d"][idx] for r in cal_records) / n
            teacher_profiles[mode_key][k] = {
                "compression_factor": k,
                "expected_acc": round(sum(gold_probs) / n, 6),
                "greedy_acc": round(greedy_acc, 6),
                "gold_probs": gold_probs,
                "total_tokens": stage_b_summary["cal_summary"][proto_key]["cum_tokens_by_depth"][f"d{k}"],
                "total_visits": stage_b_summary["cal_summary"][proto_key]["cum_visits_by_depth"][f"d{k}"],
                "total_wall_s": stage_b_summary["cal_summary"][proto_key]["cum_wall_s_by_depth"][f"d{k}"],
                "total_cpu_s": stage_b_summary["cal_summary"][proto_key]["cum_cpu_s_by_depth"][f"d{k}"],
            }

    arm_compact: dict[str, Any] = {}
    for arm_name, ev in arm_evals.items():
        s_probs = ev["per_root_probs"]
        s_gold = [s_probs[i][cal_records[i]["gold_idx"]] for i in range(n)]
        s_greedy = [
            int(max(range(len(s_probs[i])), key=lambda j: s_probs[i][j]) == cal_records[i]["gold_idx"])
            for i in range(n)
        ]
        per_factor: dict[str, Any] = {}
        for mode_key in ("free_running", "verifier_gated"):
            mode_out = {}
            for k in (2, 4, 8):
                tp = teacher_profiles[mode_key][k]
                t_gold = tp["gold_probs"]
                # Binary gold/non-gold distributional approximation error (TV and forward KL)
                tv_vals = [abs(t - s) for t, s in zip(t_gold, s_gold, strict=True)]
                kl_vals = []
                for t, s in zip(t_gold, s_gold, strict=True):
                    tc = min(max(t, 1e-6), 1.0 - 1e-6)
                    sc = min(max(s, 1e-6), 1.0 - 1e-6)
                    kl_vals.append(tc * math.log(tc / sc) + (1.0 - tc) * math.log((1.0 - tc) / (1.0 - sc)))
                # Repair preservation: fraction of roots that failed at base d=1 and succeeded at teacher d=k
                # that are now solved at student d=1!
                proto_key = "sequential_prev_answer" if mode_key == "free_running" else "verifier_feedback"
                teacher_repaired_roots = [
                    i
                    for i in range(n)
                    if cal_records[i]["protocols"]["single_attempt"]["correct"] == 0
                    and cal_records[i]["protocols"][proto_key]["greedy_correct_by_d"][k - 1] == 1
                ]
                captured = sum(s_greedy[i] for i in teacher_repaired_roots)
                repair_pres = (
                    round(captured / len(teacher_repaired_roots), 6) if teacher_repaired_roots else None
                )
                reasoning_cpu_speedup = round(tp["total_cpu_s"] / max(1e-9, base_d1_cpu), 4)
                reasoning_wall_speedup = round(tp["total_wall_s"] / max(1e-9, base_d1_wall), 4)
                combined_wall_speedup = round(reasoning_wall_speedup * k06_resident_speedup, 4)

                mode_out[f"k{k}"] = {
                    "teacher_expected_acc": tp["expected_acc"],
                    "student_d1_expected_acc": ev["expected_acc"],
                    "expected_acc_gap": round(ev["expected_acc"] - tp["expected_acc"], 6),
                    "teacher_greedy_acc": tp["greedy_acc"],
                    "student_d1_greedy_acc": ev["greedy_acc"],
                    "mean_gold_tv_error": round(sum(tv_vals) / n, 6),
                    "mean_gold_kl_error": round(sum(kl_vals) / n, 6),
                    "teacher_repaired_roots": len(teacher_repaired_roots),
                    "student_d1_captured_repairs": captured,
                    "repair_preservation_rate": repair_pres,
                    "reasoning_cpu_speedup": reasoning_cpu_speedup,
                    "reasoning_wall_speedup": reasoning_wall_speedup,
                    "resident_runtime_speedup_k06": k06_resident_speedup,
                    "combined_end_to_end_speedup": combined_wall_speedup,
                }
            per_factor[mode_key] = mode_out
        arm_compact[arm_name] = {
            "student_d1_greedy_acc": ev["greedy_acc"],
            "student_d1_expected_acc": ev["expected_acc"],
            "compression": per_factor,
        }

    # Matched-workload summary combining reasoning compression + K06 Stage D resident speedup (1.5214x)
    load_s = stage_b_summary["model_identity"]["resident_load_wall_s"]
    cold_reload_per_attempt_d4 = base_d1_wall * 4.0 + 4.0 * load_s
    resident_d4 = teacher_profiles["verifier_gated"][4]["total_wall_s"] + load_s
    resident_compact_d1 = base_d1_wall + load_s

    return {
        "schema": "dg-rsi-03.stage_g_compactification.v1",
        "cal_roots": n,
        "baseline_single_attempt_cost": {
            "total_tokens": base_d1_tokens,
            "total_visits": base_d1_visits,
            "total_wall_s": base_d1_wall,
            "total_cpu_s": base_d1_cpu,
        },
        "teacher_costs": {
            mode_k: {
                f"k{k}": {kk: vv for kk, vv in v.items() if kk != "gold_probs"}
                for k, v in inner.items()
            }
            for mode_k, inner in teacher_profiles.items()
        },
        "arms": arm_compact,
        "matched_workload_combined_benchmark": {
            "workload": "64 CAL RLT roots, 4-attempt teacher vs 1-attempt compactified student",
            "resident_load_wall_s": load_s,
            "k06_measured_resident_speedup": k06_resident_speedup,
            "cold_reload_d4_est_wall_s": round(cold_reload_per_attempt_d4, 4),
            "resident_d4_measured_wall_s": round(resident_d4, 4),
            "resident_compact_d1_measured_wall_s": round(resident_compact_d1, 4),
            "total_speedup_resident_d1_vs_resident_d4": round(resident_d4 / max(1e-9, resident_compact_d1), 4),
            "total_speedup_resident_d1_vs_cold_d4": round(
                cold_reload_per_attempt_d4 / max(1e-9, resident_compact_d1), 4
            ),
            "multiplicative_combined_speedup_d4_x_k06": round(
                (teacher_profiles["verifier_gated"][4]["total_wall_s"] / max(1e-9, base_d1_wall))
                * k06_resident_speedup,
                4,
            ),
        },
    }


def run_stage_eg(
    *,
    native_path: Path,
    tokenizer_path: Path,
    stage_bc_dir: Path,
    out_dir: Path,
    repo_root: Path,
    updates: int = 16,
    batch_size: int = 4,
    lora_rank: int = 8,
    lr: float = 2e-4,
    threads: int = 4,
    seed: int = 20261201,
) -> dict[str, Any]:
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    response_kl = _load_response_kl(repo_root)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_bc_dir = Path(stage_bc_dir)

    _suite_manifest, all_tasks = load_suite(stage_bc_dir / "rlt_suite" / "manifest.json")
    task_by_id = {t["task_id"]: t for t in all_tasks}
    priv = json.loads((stage_bc_dir / "stage_bc_private_state.json").read_text(encoding="utf-8"))
    stage_b_summary = json.loads((stage_bc_dir / "stage_b_reasoning_gym.json").read_text(encoding="utf-8"))
    train_records = priv["train_records"]
    cal_records = priv["cal_records"]

    tok = Tokenizer.from_file(str(tokenizer_path))

    t_load0 = time.perf_counter()
    base_model = load_isolated_aleph_bf16(native_path, ALEPH_SOURCE_SHA256)
    load_s = time.perf_counter() - t_load0
    print(f"[Stage E] Loaded isolated real Aleph-100M BF16 weights in {load_s:.2f}s", flush=True)

    coda = CodaPEFTStudent(base_model, rank=lora_rank, alpha=float(2 * lora_rank))
    total_params = sum(p.numel() for p in base_model.parameters())
    trainable_params = sum(p.numel() for p in coda.trainable_params())
    init_adapter_state = {
        name: p.detach().clone() for name, p in coda.named_parameters() if p.requires_grad
    }

    # Exact parity check: full 24-visit AlephCPU.reference vs frozen-core h21 + zero-init CodaPEFTStudent!
    test_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    with torch.inference_mode():
        ref_full = base_model.reference(test_ids, reasoning=2, answer=1)
        h21_test = run_frozen_core_h21(base_model, test_ids)
        coda_out = coda.forward_from_h21(h21_test)
        parity_max_diff = float((ref_full - coda_out).abs().max().item())
    print(
        f"[Stage E] CodaPEFT exact parity vs full 24-visit AlephCPU.reference: max_abs_diff={parity_max_diff:.2e} "
        f"| trainable={trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.3f}%)",
        flush=True,
    )

    # Build shuffled donor map for TRAIN Arm D (same family wrong candidate)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for rec in train_records:
        by_fam.setdefault(rec["family"], []).append(rec)
    shuf_donor: dict[str, dict[str, Any]] = {}
    for _fam, grp in by_fam.items():
        for i, rec in enumerate(grp):
            donor = grp[(i + 1) % len(grp)]
            donor_task = task_by_id[donor["task_id"]]
            shuf_donor[rec["task_id"]] = donor_task["candidates"][donor["best_wrong_idx"]]

    # --- Precompute exact frozen visit-21 hidden states (blocks 0..10) for TRAIN & CAL ---
    t_core_w0 = time.perf_counter()
    t_core_c0 = time.process_time()

    train_items: list[dict[str, Any]] = []
    train_response_tokens = 0
    for idx, rec in enumerate(train_records, 1):
        tid = rec["task_id"]
        task = task_by_id[tid]
        cands = task["candidates"]
        gold_idx = rec["gold_idx"]
        wrong_idx = rec["best_wrong_idx"]
        gold_str = format_candidate(cands[gold_idx])
        wrong_cand = cands[wrong_idx]
        wrong_code = rec["verdicts"][wrong_idx]["code"]

        p_student = format_base_prompt(task)
        p_prev = format_refinement_prompt(
            task, [{"candidate": wrong_cand, "passed": False, "code": wrong_code}], include_verifier=False
        )
        p_ver = format_refinement_prompt(
            task, [{"candidate": wrong_cand, "passed": False, "code": wrong_code}], include_verifier=True
        )
        p_shuf = format_refinement_prompt(
            task, [{"candidate": shuf_donor[tid], "passed": False, "code": "shuffled"}], include_verifier=False
        )

        # For Arm B & C (unverified previous-answer reference), use the model's own attempt-2 candidate so
        # Arms B/C/D have ZERO verified gold label access!
        c2_idx = rec["protocols"]["sequential_prev_answer"]["greedy_idxs"][1]
        unverified_target_str = format_candidate(cands[c2_idx])

        item: dict[str, Any] = {"task_id": tid, "family": rec["family"]}
        keys_and_pairs = (
            ("s_verified", p_student, gold_str),
            ("t_ver_verified", p_ver, gold_str),
            ("s_unverified", p_student, unverified_target_str),
            ("t_prev_unverified", p_prev, unverified_target_str),
            ("t_shuf_unverified", p_shuf, unverified_target_str),
        )
        encoded = [_encode_pair(tok, pt, rt) for _, pt, rt in keys_and_pairs]
        h21_list = run_frozen_core_batch(base_model, [e[0] for e in encoded])
        for (key, _, _), (seq, p_len), h21 in zip(keys_and_pairs, encoded, h21_list, strict=True):
            item[key] = {"seq_ids": seq, "p_len": p_len, "h21": h21, "r_len": len(seq) - p_len}
        train_response_tokens += item["s_verified"]["r_len"]
        train_items.append(item)
        if idx % 8 == 0 or idx == len(train_records):
            elapsed = time.perf_counter() - t_core_w0
            print(f"[Stage E] Cached TRAIN frozen-core h21 {idx}/{len(train_records)} ({elapsed:.1f}s)", flush=True)

    # Precompute frozen-core h21 for all 64 CAL roots x candidates (batched per root!)
    cal_items: list[dict[str, Any]] = []
    for idx, rec in enumerate(cal_records, 1):
        tid = rec["task_id"]
        task = task_by_id[tid]
        p_student = format_base_prompt(task)
        encoded_cands = [_encode_pair(tok, p_student, format_candidate(cand)) for cand in task["candidates"]]
        h21_cands = run_frozen_core_batch(base_model, [e[0] for e in encoded_cands])
        cand_caches = [
            {"seq_ids": seq, "p_len": p_len, "h21": h21}
            for (seq, p_len), h21 in zip(encoded_cands, h21_cands, strict=True)
        ]
        cal_items.append(
            {"task_id": tid, "family": rec["family"], "gold_idx": rec["gold_idx"], "candidates": cand_caches}
        )
        if idx % 16 == 0 or idx == len(cal_records):
            elapsed = time.perf_counter() - t_core_w0
            print(f"[Stage E] Cached CAL frozen-core h21 {idx}/{len(cal_records)} ({elapsed:.1f}s)", flush=True)

    core_cache_wall_s = time.perf_counter() - t_core_w0
    core_cache_cpu_s = time.process_time() - t_core_c0

    # Free base_model's frozen core blocks (0..10) BEFORE teacher scoring & optimizer steps to minimize RAM!
    for i in range(11):
        base_model.blocks[i] = nn.Identity()
    import gc
    gc.collect()

    # Precompute frozen teacher logits for Arms B, D, E (separate teacher scoring accounting!)
    t_teach_w0 = time.perf_counter()
    t_teach_c0 = time.process_time()
    coda.eval()
    with torch.inference_mode():
        for item in train_items:
            for key in ("t_prev_unverified", "t_shuf_unverified", "t_ver_verified"):
                entry = item[key]
                t_logits, t_labels = _pack_response_logits_for_kl(coda, entry["h21"], entry["seq_ids"], entry["p_len"])
                entry["fixed_teacher_logits"] = t_logits.to(torch.float16)
                entry["fixed_teacher_labels"] = t_labels
    teacher_score_wall_s = time.perf_counter() - t_teach_w0
    teacher_score_cpu_s = time.process_time() - t_teach_c0

    # Evaluate untrained real Aleph-100M baseline on CAL
    baseline_eval = evaluate_student_on_cal(coda, cal_items)
    print(
        f"[Stage E] Baseline Aleph-100M BF16 CAL: greedy={baseline_eval['greedy_acc']:.4f}, "
        f"expected={baseline_eval['expected_acc']:.4f}",
        flush=True,
    )

    ARMS = (
        ("A_verified_sft", "verified_target_only", "sft"),
        ("B_fixed_reference_kl", "unverified_prev_context_only", "fixed_prev_kl"),
        ("C_moving_reference_kl", "unverified_prev_context_only", "moving_prev_kl"),
        ("D_shuffled_reference_kl", "unverified_shuffled_context_only", "shuffled_kl"),
        ("E_verifier_guided_fixed_ref", "verifier_feedback_and_verified_target", "fixed_ver_kl"),
        ("F_verifier_guided_moving_ref", "verifier_feedback_and_verified_target", "moving_ver_kl"),
        ("G_mixed_sft_recursive_kl", "verifier_feedback_and_verified_target", "mixed_sft_moving_ver_kl"),
    )

    # Deterministic batch order matched across ALL 7 arms!
    n_train = len(train_items)
    batch_schedule: list[list[int]] = []
    for step in range(updates):
        start = (step * batch_size) % n_train
        batch_schedule.append([(start + j) % n_train for j in range(batch_size)])

    arm_receipts: dict[str, Any] = {}
    arm_evals_full: dict[str, dict[str, Any]] = {"baseline_untrained": baseline_eval}

    for arm_name, label_access, mode in ARMS:
        coda.reset_adapters(init_adapter_state)
        coda.train()
        opt = torch.optim.AdamW(coda.trainable_params(), lr=lr, weight_decay=0.01)

        t_fit_w0 = time.perf_counter()
        t_fit_c0 = time.process_time()
        loss_curve: list[float] = []
        trained_resp_tokens = 0
        teacher_fwd_calls = 0

        for _step_idx, b_idxs in enumerate(batch_schedule):
            opt.zero_grad()
            step_loss = torch.tensor(0.0, dtype=torch.float32)
            for bi in b_idxs:
                item = train_items[bi]
                if mode == "sft":
                    s_entry = item["s_verified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    loss_i = _response_ce_loss(s_logits, s_labels)
                    trained_resp_tokens += s_entry["r_len"]
                elif mode == "fixed_prev_kl":
                    s_entry = item["s_unverified"]
                    t_entry = item["t_prev_unverified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    loss_i = response_kl(
                        s_logits,
                        t_entry["fixed_teacher_logits"].float(),
                        s_labels,
                        t_entry["fixed_teacher_labels"],
                        direction="forward",
                    )
                    trained_resp_tokens += s_entry["r_len"]
                elif mode == "moving_prev_kl":
                    s_entry = item["s_unverified"]
                    t_entry = item["t_prev_unverified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    with torch.no_grad():
                        t_logits, t_labels = _pack_response_logits_for_kl(
                            coda, t_entry["h21"], t_entry["seq_ids"], t_entry["p_len"]
                        )
                    teacher_fwd_calls += 1
                    loss_i = response_kl(s_logits, t_logits, s_labels, t_labels, direction="forward")
                    trained_resp_tokens += s_entry["r_len"]
                elif mode == "shuffled_kl":
                    s_entry = item["s_unverified"]
                    t_entry = item["t_shuf_unverified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    loss_i = response_kl(
                        s_logits,
                        t_entry["fixed_teacher_logits"].float(),
                        s_labels,
                        t_entry["fixed_teacher_labels"],
                        direction="forward",
                    )
                    trained_resp_tokens += s_entry["r_len"]
                elif mode == "fixed_ver_kl":
                    s_entry = item["s_verified"]
                    t_entry = item["t_ver_verified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    loss_i = response_kl(
                        s_logits,
                        t_entry["fixed_teacher_logits"].float(),
                        s_labels,
                        t_entry["fixed_teacher_labels"],
                        direction="forward",
                    )
                    trained_resp_tokens += s_entry["r_len"]
                elif mode == "moving_ver_kl":
                    s_entry = item["s_verified"]
                    t_entry = item["t_ver_verified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    with torch.no_grad():
                        t_logits, t_labels = _pack_response_logits_for_kl(
                            coda, t_entry["h21"], t_entry["seq_ids"], t_entry["p_len"]
                        )
                    teacher_fwd_calls += 1
                    loss_i = response_kl(s_logits, t_logits, s_labels, t_labels, direction="forward")
                    trained_resp_tokens += s_entry["r_len"]
                elif mode == "mixed_sft_moving_ver_kl":
                    s_entry = item["s_verified"]
                    t_entry = item["t_ver_verified"]
                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    with torch.no_grad():
                        t_logits, t_labels = _pack_response_logits_for_kl(
                            coda, t_entry["h21"], t_entry["seq_ids"], t_entry["p_len"]
                        )
                    teacher_fwd_calls += 1
                    loss_sft = _response_ce_loss(s_logits, s_labels)
                    loss_kl = response_kl(s_logits, t_logits, s_labels, t_labels, direction="forward")
                    loss_i = 0.5 * loss_sft + 0.5 * loss_kl
                    trained_resp_tokens += s_entry["r_len"]
                else:
                    raise ValueError(mode)
                step_loss = step_loss + loss_i / float(len(b_idxs))
            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(coda.trainable_params(), 1.0)
            opt.step()
            loss_curve.append(round(float(step_loss.item()), 6))

        fit_wall_s = time.perf_counter() - t_fit_w0
        fit_cpu_s = time.process_time() - t_fit_c0

        # Measure parameter displacement norm to verify real non-trivial weight updates
        delta_l2 = math.sqrt(
            sum(
                float((p.detach() - init_adapter_state[n]).square().sum().item())
                for n, p in coda.named_parameters()
                if p.requires_grad
            )
        )

        cal_eval = evaluate_student_on_cal(coda, cal_items)
        arm_evals_full[arm_name] = cal_eval
        arm_receipts[arm_name] = {
            "label_access": label_access,
            "optimizer_updates": updates,
            "batch_size": batch_size,
            "trained_response_tokens": trained_resp_tokens,
            "moving_teacher_fwd_calls": teacher_fwd_calls,
            "loss_start": loss_curve[0],
            "loss_end": loss_curve[-1],
            "loss_curve": loss_curve,
            "adapter_delta_l2": round(delta_l2, 6),
            "fit_wall_s": round(fit_wall_s, 4),
            "fit_cpu_s": round(fit_cpu_s, 4),
            "cal_greedy_acc": cal_eval["greedy_acc"],
            "cal_expected_acc": cal_eval["expected_acc"],
            "cal_greedy_delta_vs_base": round(cal_eval["greedy_acc"] - baseline_eval["greedy_acc"], 6),
            "cal_expected_delta_vs_base": round(cal_eval["expected_acc"] - baseline_eval["expected_acc"], 6),
            "cal_mean_cand_entropy": cal_eval["mean_cand_entropy"],
            "cal_eval_wall_s": cal_eval["eval_wall_s"],
            "cal_eval_cpu_s": cal_eval["eval_cpu_s"],
        }
        print(
            f"[Stage E] {arm_name}: loss {loss_curve[0]:.4f}->{loss_curve[-1]:.4f} | "
            f"CAL greedy={cal_eval['greedy_acc']:.4f} ({cal_eval['greedy_acc'] - baseline_eval['greedy_acc']:+.4f}) "
            f"exp={cal_eval['expected_acc']:.4f} ({cal_eval['expected_acc'] - baseline_eval['expected_acc']:+.4f}) | "
            f"fit={fit_wall_s:.1f}s",
            flush=True,
        )

    # Re-verify source checkpoint was NEVER mutated!
    source_unchanged = file_sha256(native_path) == ALEPH_SOURCE_SHA256

    stage_e_receipt = {
        "schema": "dg-rsi-03.stage_e_student_fit.v1",
        "checkpoint_custody": {
            "model_name": "aleph-100m-native-bf16-isolated-copy",
            "source_sha256": ALEPH_SOURCE_SHA256,
            "source_unchanged_after_run": source_unchanged,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_fraction": round(trainable_params / total_params, 6),
            "peft_scope": (
                "rank-8 FP32 LoRA on answer-coda blocks 11,12,13 (q,kp,v,o,gate,up,down) "
                "+ final RMSNorm; base BF16 frozen"
            ),
            "step0_parity_max_abs_diff_vs_full_24visit": round(parity_max_diff, 8),
        },
        "training_contract": {
            "train_roots": len(train_records),
            "cal_roots": len(cal_records),
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": 0.01,
            "updates_per_arm": updates,
            "batch_size": batch_size,
            "kl_module": "training/rlt_gym/rsi02/response_kl.py",
            "threads": threads,
        },
        "separate_compute_accounting": {
            "generation_wall_s_stage_b": stage_b_summary["runtime_totals"]["total_wall_s"],
            "generation_cpu_s_stage_b": stage_b_summary["runtime_totals"]["total_cpu_s"],
            "isolated_weight_load_wall_s": round(load_s, 4),
            "frozen_core_h21_cache_wall_s": round(core_cache_wall_s, 4),
            "frozen_core_h21_cache_cpu_s": round(core_cache_cpu_s, 4),
            "fixed_teacher_scoring_wall_s": round(teacher_score_wall_s, 4),
            "fixed_teacher_scoring_cpu_s": round(teacher_score_cpu_s, 4),
            "total_student_fit_wall_s_all_7_arms": round(sum(v["fit_wall_s"] for v in arm_receipts.values()), 4),
            "total_student_fit_cpu_s_all_7_arms": round(sum(v["fit_cpu_s"] for v in arm_receipts.values()), 4),
            "total_cal_eval_wall_s_all_7_arms": round(sum(v["cal_eval_wall_s"] for v in arm_receipts.values()), 4),
        },
        "baseline_untrained_cal": {k: v for k, v in baseline_eval.items() if k != "per_root_probs"},
        "arms": arm_receipts,
    }

    stage_g_receipt = compute_stage_g_compactification(
        stage_b_summary=stage_b_summary,
        cal_records=cal_records,
        arm_evals=arm_evals_full,
    )

    (out_dir / "stage_e_student_fit.json").write_text(
        json.dumps(stage_e_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "stage_g_compactification.json").write_text(
        json.dumps(stage_g_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("[Stage E/G] COMPLETE — receipts written.", flush=True)
    return {"stage_e": stage_e_receipt, "stage_g": stage_g_receipt}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--stage-bc-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    run_stage_eg(
        native_path=args.native,
        tokenizer_path=args.tokenizer,
        stage_bc_dir=args.stage_bc_dir,
        out_dir=args.out_dir,
        repo_root=root,
        updates=args.updates,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
