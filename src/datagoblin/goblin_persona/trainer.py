"""Real PyTorch/PEFT LoRA Goblin SFT + Constitutional DPO trainer & HF evaluator.

Implements:
- Pixieology's separated two-stage schedule (Pass 1: pure JSON action verdicts,
  Pass 2: paired plain+goblin prose, chronicle grounding, introspective reflection,
  and adversarial overrides with optional action rehearsal to prevent forgetting);
- Optional Stage 3: Open Character Training Constitutional DPO using PEFT's
  ``disable_adapter()`` context (zero extra GPU VRAM for the reference model);
- Optional low-overhead special-token embedding delta (IDs < 16) for raw pretrained
  checkpoints whose ChatML special tokens (``<|im_start|>`` / ``<|im_end|>``) start
  nearly collinear (e.g. Aleph-A-1B shard_104);
- Deterministic greedy HF evaluation on ``goblin_eval_holdout.jsonl`` (with and
  without ``--strip-system-prompt``) plus residual-stream Persona-Vector /
  Assistant-Axis cosine separation probing before and after training.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_file, sha256_json

from .scoring import certify_goblin_candidate

SUPPORTED_PRESETS: dict[str, dict[str, Any]] = {
    "aleph-a-1b": {
        "architecture": "LlamaForCausalLM (unrolled 24-visit Aleph-A-1B)",
        "lora_r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "recommended_vram": "6G",
        "learning_rate": 2e-4,
        "max_seq_len": 1536,
    },
    "dory-1.0-4b": {
        "architecture": "Nemotron-Labs Dory-1.0-4B BF16",
        "lora_r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "recommended_vram": "12G",
        "learning_rate": 1.5e-4,
        "max_seq_len": 1024,
    },
    "qwen3-1.7b": {
        "architecture": "Qwen3-1.7B / Bonsai-1.7B",
        "lora_r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "recommended_vram": "6G",
        "learning_rate": 2e-4,
        "max_seq_len": 768,
    },
    "qwen3-0.8b": {
        "architecture": "Qwen3-0.8B / 4GB local preset",
        "lora_r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "recommended_vram": "4G",
        "learning_rate": 3e-4,
        "max_seq_len": 512,
    },
}


@dataclass(frozen=True)
class GoblinSFTConfig:
    model_path: str
    corpus_dir: str
    out_dir: str
    preset: str = "aleph-a-1b"
    schedule: str = "two_stage"  # "two_stage" (action -> prose+rehearsal) or "mixed"
    epochs_action: int = 3
    epochs_prose: int = 5
    epochs_mixed: int = 4
    action_rehearsal_ratio: float = 0.5
    run_dpo: bool = False
    epochs_dpo: int = 3
    dpo_beta: float = 0.1
    dpo_learning_rate: float = 5e-5
    dpo_rpo_alpha: float = 0.25
    dpo_anchor_sft_weight: float = 0.0
    batch_size: int = 1
    grad_accum: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    max_seq_len: int = 1536
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    train_special_embeds: int = 16
    stream_sft_jsonl: str = ""
    dose_checkpoints: tuple[float, ...] = (0.33, 0.66, 1.0)
    seed: int = 17
    bf16: bool = True
    gradient_checkpointing: bool = True
    load_in_4bit: bool = False
    local_files_only: bool = True
    execute: bool = False


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"SFT dataset file missing: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_training_plan(config: GoblinSFTConfig) -> dict[str, Any]:
    """Produce an auditable offline SFT/DPO training plan (validating dataset SHA-256 and counts)."""
    corpus = Path(config.corpus_dir)
    if config.schedule not in ("two_stage", "mixed"):
        raise ValueError(f"unsupported schedule: {config.schedule!r}")
    if config.preset not in SUPPORTED_PRESETS:
        raise ValueError(f"unsupported preset: {config.preset!r}")

    preset_meta = SUPPORTED_PRESETS[config.preset]
    stages: list[dict[str, Any]] = []
    if config.schedule == "two_stage":
        action_file = corpus / "goblin_sft_action_train.jsonl"
        prose_file = corpus / "goblin_sft_prose_train.jsonl"
        action_rows = _load_jsonl(action_file)
        prose_rows = _load_jsonl(prose_file)
        rehearsal_n = round(len(action_rows) * max(0.0, min(1.0, config.action_rehearsal_ratio)))
        stages.append(
            {
                "stage": "pass1_action_verdicts",
                "dataset_file": action_file.name,
                "dataset_sha256": sha256_file(action_file),
                "rows": len(action_rows),
                "epochs": config.epochs_action,
                "estimated_optimizer_steps": max(
                    1,
                    math.ceil((len(action_rows) * config.epochs_action) / (config.batch_size * config.grad_accum)),
                ),
            }
        )
        stages.append(
            {
                "stage": "pass2_prose_persona_grounding",
                "dataset_file": prose_file.name,
                "dataset_sha256": sha256_file(prose_file),
                "rehearsal_file": action_file.name if rehearsal_n > 0 else "",
                "rehearsal_rows_per_epoch": rehearsal_n,
                "rows": len(prose_rows) + rehearsal_n,
                "epochs": config.epochs_prose,
                "estimated_optimizer_steps": max(
                    1,
                    math.ceil(
                        ((len(prose_rows) + rehearsal_n) * config.epochs_prose)
                        / (config.batch_size * config.grad_accum)
                    ),
                ),
            }
        )
    else:
        mixed_file = corpus / "goblin_sft_mixed_train.jsonl"
        mixed_rows = _load_jsonl(mixed_file)
        stages.append(
            {
                "stage": "mixed_action_and_prose",
                "dataset_file": mixed_file.name,
                "dataset_sha256": sha256_file(mixed_file),
                "rows": len(mixed_rows),
                "epochs": config.epochs_mixed,
                "estimated_optimizer_steps": max(
                    1,
                    math.ceil((len(mixed_rows) * config.epochs_mixed) / (config.batch_size * config.grad_accum)),
                ),
            }
        )

    if config.run_dpo:
        dpo_file = corpus / "goblin_dpo_pairs_train.jsonl"
        dpo_rows = _load_jsonl(dpo_file)
        stages.append(
            {
                "stage": "pass3_constitutional_dpo",
                "dataset_file": dpo_file.name,
                "dataset_sha256": sha256_file(dpo_file),
                "rows": len(dpo_rows),
                "epochs": config.epochs_dpo,
                "beta": config.dpo_beta,
                "learning_rate": config.dpo_learning_rate,
                "rpo_alpha": config.dpo_rpo_alpha,
                "anchor_sft_weight": config.dpo_anchor_sft_weight,
                "reference_policy": "frozen_sft_adapter",
                "estimated_optimizer_steps": max(1, math.ceil((len(dpo_rows) * config.epochs_dpo) / 2)),
            }
        )

    dpo_flag = " --run-dpo" if config.run_dpo else ""
    plan: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_sft.plan.v1",
        "config": asdict(config),
        "preset_defaults": preset_meta,
        "loss_masking": "assistant_completion_only_ignore_prompt_minus_100",
        "stages": stages,
        "dpo_followup_file": "goblin_dpo_pairs_train.jsonl",
        "holdout_eval_file": "goblin_eval_holdout.jsonl",
        "vramorama_command_template": (
            f"vramorama run --vram {preset_meta['recommended_vram']} --owner goblin-sft-{config.preset} "
            f"--max-commit 92 --guard-power 60 --restart 3 -- "
            f"python -m datagoblin.goblin_persona train --model-path {config.model_path} "
            f"--corpus-dir {config.corpus_dir} --out-dir {config.out_dir} --preset {config.preset} "
            f"--schedule {config.schedule}{dpo_flag} --execute"
        ),
        "weights_loaded": False,
        "promotion_authorized": False,
    }
    plan["plan_sha256"] = sha256_json(plan)
    return plan


def _render_prompt_and_completion(row: dict[str, Any], *, strip_system_prompt: bool = False) -> tuple[str, str]:
    messages = list(row.get("messages") or [])
    parts: list[str] = []
    completion = str(row.get("completion", ""))
    last_asst_idx = -1
    for i, msg in enumerate(messages):
        if str(msg.get("role", "")) == "assistant":
            last_asst_idx = i
    for i, msg in enumerate(messages):
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role == "system":
            if not strip_system_prompt:
                parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            if i == last_asst_idx:
                completion = content
            else:
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
    if not any("<|im_start|>user\n" in p for p in parts):
        parts.append(f"<|im_start|>user\n{row.get('prompt', '')}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts), f"{completion}<|im_end|>"


def _render_dpo_prompt(row: dict[str, Any]) -> str:
    parts: list[str] = []
    sys_p = str(row.get("system_prompt") or "").strip()
    if sys_p:
        parts.append(f"<|im_start|>system\n{sys_p}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{row['prompt']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float, min_ratio: float = 0.1) -> float:
    total = max(1, total_steps)
    warmup = max(1, round(total * warmup_ratio))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _pack_prompt_and_completion_ids(
    prompt_ids: list[int],
    comp_ids: list[int],
    *,
    max_seq_len: int,
) -> tuple[list[int], int]:
    """Pack prompt + completion token IDs within max_seq_len while preserving completion tokens."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    comp = list(comp_ids[: max(1, max_seq_len - 1)])
    max_prompt = max(1, max_seq_len - len(comp))
    prompt = list(prompt_ids)
    if len(prompt) > max_prompt:
        head_keep = max_prompt // 2
        tail_keep = max_prompt - head_keep
        prompt = (prompt[:head_keep] if head_keep > 0 else []) + (prompt[-tail_keep:] if tail_keep > 0 else [])
    input_ids = (prompt + comp)[:max_seq_len]
    prompt_len = min(len(prompt), len(input_ids))
    return input_ids, prompt_len


def _anchored_dpo_components(
    pol_c: float,
    pol_r: float,
    ref_c: float,
    ref_r: float,
    chosen_nll: float,
    *,
    beta: float,
    rpo_alpha: float,
) -> tuple[float, float]:
    """Pure-Python RPO/anchored-DPO margin and scalar loss check for offline verification."""
    margin = (pol_c - ref_c) - (pol_r - ref_r)
    scaled = beta * margin
    dpo_loss = math.log1p(math.exp(-scaled)) if scaled >= 0.0 else -scaled + math.log1p(math.exp(scaled))
    return margin, dpo_loss + (rpo_alpha * chosen_nll)


def _completion_logprob_and_nll(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    *,
    max_seq_len: int,
    device: Any,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    comp_ids = tokenizer.encode(f"{completion_text}<|im_end|>", add_special_tokens=False)
    input_ids, prompt_len = _pack_prompt_and_completion_ids(prompt_ids, comp_ids, max_seq_len=max_seq_len)
    if len(input_ids) <= prompt_len:
        zero = torch.tensor(0.0, device=device)
        return zero, zero
    inp = torch.tensor([input_ids], dtype=torch.long, device=device)
    logits = model(input_ids=inp).logits[0, :-1, :].float()
    targets = inp[0, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    start_idx = max(0, prompt_len - 1)
    comp_lp = tok_lp[start_idx:]
    return comp_lp.sum(), -comp_lp.mean()


def _completion_logprob(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    *,
    max_seq_len: int,
    device: Any,
) -> Any:
    sum_lp, _mean_nll = _completion_logprob_and_nll(
        model, tokenizer, prompt_text, completion_text, max_seq_len=max_seq_len, device=device
    )
    return sum_lp


def _save_special_embed_delta(base_embed: Any, orig_slice: Any, out_dir: Path) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cur_slice = base_embed.weight.detach()[: orig_slice.shape[0]].cpu().clone()
    delta = (cur_slice.float() - orig_slice.float()).to(torch.bfloat16)
    payload = {"special_embed_delta": delta, "n_special": int(orig_slice.shape[0])}
    torch.save(payload, out_dir / "special_embed_delta.pt")
    cos_before = float(F.cosine_similarity(orig_slice[1:2].float(), orig_slice[2:3].float()).item())
    cos_after = float(F.cosine_similarity(cur_slice[1:2].float(), cur_slice[2:3].float()).item())
    return {
        "n_special": int(orig_slice.shape[0]),
        "delta_l2_norm": round(float(delta.float().norm().item()), 6),
        "special_token_cos_1_2_before": round(cos_before, 6),
        "special_token_cos_1_2_after": round(cos_after, 6),
    }


def _apply_special_embed_delta(model: Any, adapter_dir: Path) -> bool:
    delta_path = adapter_dir / "special_embed_delta.pt"
    if not delta_path.is_file():
        return False
    import torch

    payload = torch.load(delta_path, map_location="cpu", weights_only=True)
    delta = payload["special_embed_delta"]
    n_sp = int(payload["n_special"])
    embed = model.get_input_embeddings()
    with torch.no_grad():
        embed.weight[:n_sp].add_(delta.to(device=embed.weight.device, dtype=embed.weight.dtype))
    return True


def run_goblin_sft_training(config: GoblinSFTConfig) -> dict[str, Any]:
    """Write training plan and—when ``config.execute=True``—run real LoRA SFT (+ optional DPO)."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = build_training_plan(config)
    (out_dir / "training_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not config.execute:
        return plan

    try:
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Executing real Goblin SFT requires optional packages: torch, transformers, and peft."
        ) from exc

    t_start = time.perf_counter()
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=config.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (config.bf16 and torch.cuda.is_available()) else torch.float32
    model_kwargs: dict[str, Any] = {
        "local_files_only": config.local_files_only,
        "dtype": dtype,
    }
    if config.load_in_4bit:
        model_kwargs["load_in_4bit"] = True
        model_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(config.model_path, **model_kwargs)
    if not config.load_in_4bit:
        base_model.to(device)
    if config.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()
    base_model.config.use_cache = False

    preset_meta = SUPPORTED_PRESETS[config.preset]
    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(preset_meta["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    # Optionally train only the first N special token embeddings (e.g. <|im_start|>, <|im_end|>)
    embed_layer = model.get_input_embeddings()
    orig_special_slice = None
    embed_hook_handle = None
    if config.train_special_embeds > 0 and embed_layer is not None and not config.load_in_4bit:
        n_sp = min(config.train_special_embeds, int(embed_layer.weight.shape[0]))
        orig_special_slice = embed_layer.weight.detach()[:n_sp].cpu().clone()
        embed_layer.weight.requires_grad_(True)
        grad_mask = torch.zeros((embed_layer.weight.shape[0], 1), device=device, dtype=embed_layer.weight.dtype)
        grad_mask[:n_sp] = 1.0

        def _mask_embed_grad(grad: Any) -> Any:
            return grad * grad_mask

        embed_hook_handle = embed_layer.weight.register_hook(_mask_embed_grad)

    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    corpus = Path(config.corpus_dir)
    rng = random.Random(config.seed)
    stage_summaries: list[dict[str, Any]] = []
    global_step = 0
    total_tokens = 0

    for stage_spec in plan["stages"]:
        stage_name = str(stage_spec["stage"])
        if stage_name == "pass3_constitutional_dpo":
            # Save the pre-DPO SFT-only adapter and load a frozen copy as true pi_SFT reference
            post_sft_dir = out_dir / "adapter_post_sft"
            post_sft_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(post_sft_dir))
            tokenizer.save_pretrained(str(post_sft_dir))
            if orig_special_slice is not None and embed_layer is not None:
                _save_special_embed_delta(embed_layer, orig_special_slice, post_sft_dir)
            if embed_layer is not None:
                embed_layer.weight.requires_grad_(False)
            model.load_adapter(str(post_sft_dir), adapter_name="sft_ref", is_trainable=False)
            model.set_adapter("default")
            dpo_trainable = [p for n, p in model.named_parameters() if p.requires_grad and "sft_ref" not in n]
            dpo_optimizer = torch.optim.AdamW(dpo_trainable, lr=float(stage_spec["learning_rate"]), weight_decay=0.01)

            dpo_rows = _load_jsonl(corpus / str(stage_spec["dataset_file"]))
            dpo_epochs = int(stage_spec["epochs"])
            dpo_beta = float(stage_spec["beta"])
            rpo_alpha = float(stage_spec.get("rpo_alpha", config.dpo_rpo_alpha))
            anchor_w = float(stage_spec.get("anchor_sft_weight", config.dpo_anchor_sft_weight))
            anchor_pool: list[dict[str, Any]] = []
            if anchor_w > 0.0:
                prose_train = corpus / "goblin_sft_prose_train.jsonl"
                action_train = corpus / "goblin_sft_action_train.jsonl"
                if prose_train.is_file():
                    anchor_pool.extend(
                        r for r in _load_jsonl(prose_train) if r.get("lane") == "receipt_chronicle_narration"
                    )
                if action_train.is_file():
                    anchor_pool.extend(_load_jsonl(action_train)[:160])

            dpo_losses: list[float] = []
            dpo_margins: list[float] = []
            anchor_losses: list[float] = []
            dpo_optimizer.zero_grad(set_to_none=True)
            seen = 0
            total_dpo = max(1, len(dpo_rows) * dpo_epochs)
            for _ep in range(dpo_epochs):
                shuffled = list(dpo_rows)
                rng.shuffle(shuffled)
                for row in shuffled:
                    prompt_s = _render_dpo_prompt(row)
                    chosen_s = str(row["chosen"])
                    rejected_s = str(row["rejected"])
                    with torch.no_grad():
                        model.set_adapter("sft_ref")
                        ref_c, _ = _completion_logprob_and_nll(
                            model, tokenizer, prompt_s, chosen_s, max_seq_len=config.max_seq_len, device=device
                        )
                        ref_r, _ = _completion_logprob_and_nll(
                            model, tokenizer, prompt_s, rejected_s, max_seq_len=config.max_seq_len, device=device
                        )
                    model.set_adapter("default")
                    pol_c, chosen_nll = _completion_logprob_and_nll(
                        model, tokenizer, prompt_s, chosen_s, max_seq_len=config.max_seq_len, device=device
                    )
                    pol_r, _ = _completion_logprob_and_nll(
                        model, tokenizer, prompt_s, rejected_s, max_seq_len=config.max_seq_len, device=device
                    )
                    margin = (pol_c - ref_c) - (pol_r - ref_r)
                    loss = -F.logsigmoid(dpo_beta * margin) + (rpo_alpha * chosen_nll)
                    (loss / 2.0).backward()
                    dpo_losses.append(float(loss.detach().cpu().item()))
                    dpo_margins.append(float(margin.detach().cpu().item()))

                    if anchor_w > 0.0 and anchor_pool:
                        a_row = anchor_pool[rng.randrange(len(anchor_pool))]
                        a_prompt, a_comp = _render_prompt_and_completion(a_row)
                        _, a_nll = _completion_logprob_and_nll(
                            model,
                            tokenizer,
                            a_prompt,
                            a_comp.removesuffix("<|im_end|>"),
                            max_seq_len=config.max_seq_len,
                            device=device,
                        )
                        ((anchor_w * a_nll) / 2.0).backward()
                        anchor_losses.append(float(a_nll.detach().cpu().item()))

                    seen += 1
                    if seen % 2 == 0 or seen == total_dpo:
                        torch.nn.utils.clip_grad_norm_(dpo_trainable, 1.0)
                        dpo_optimizer.step()
                        dpo_optimizer.zero_grad(set_to_none=True)
                        global_step += 1

            model.set_adapter("default")
            model.delete_adapter("sft_ref")
            if seen == 0:
                raise RuntimeError(
                    f"Stage {stage_name!r} trained 0 pairs; increase max_seq_len (currently {config.max_seq_len})."
                )
            stage_summaries.append(
                {
                    "stage": stage_name,
                    "reference_policy": "frozen_sft_adapter",
                    "rpo_alpha": rpo_alpha,
                    "anchor_sft_weight": anchor_w,
                    "pairs_trained": seen,
                    "mean_dpo_loss": round(sum(dpo_losses) / max(1, len(dpo_losses)), 6),
                    "final_dpo_loss": round(dpo_losses[-1], 6) if dpo_losses else None,
                    "mean_reward_margin": round(sum(dpo_margins) / max(1, len(dpo_margins)), 6),
                    "mean_anchor_nll": round(sum(anchor_losses) / len(anchor_losses), 6) if anchor_losses else None,
                }
            )
            continue

        base_rows = _load_jsonl(corpus / str(stage_spec["dataset_file"]))
        rehearsal_file = str(stage_spec.get("rehearsal_file") or "")
        rehearsal_pool = _load_jsonl(corpus / rehearsal_file) if rehearsal_file else []
        rehearsal_n = int(stage_spec.get("rehearsal_rows_per_epoch") or 0)
        epochs = int(stage_spec["epochs"])
        batch_sz = max(1, int(config.batch_size))
        grad_acc = max(1, int(config.grad_accum))
        total_examples = max(1, (len(base_rows) + rehearsal_n) * epochs)
        est_batches = max(1, math.ceil(total_examples / batch_sz))
        est_steps = max(1, math.ceil(est_batches / grad_acc))
        saved_fractions: set[float] = set()
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        pad_id = int(tokenizer.pad_token_id)

        seen = 0
        micro_batches = 0
        stage_opt_step = 0
        for _epoch in range(epochs):
            epoch_rows = list(base_rows)
            if config.stream_sft_jsonl:
                stream_path = Path(config.stream_sft_jsonl)
                if stream_path.is_file():
                    want_group = "action" if "action" in stage_name else "prose"
                    for s_row in _load_jsonl(stream_path):
                        row_group = str(s_row.get("pass_group", "prose"))
                        if stage_name == "mixed_action_and_prose" or row_group == want_group:
                            epoch_rows.append(s_row)
            if rehearsal_pool and rehearsal_n > 0:
                rehearsal_sample = list(rehearsal_pool)
                rng.shuffle(rehearsal_sample)
                epoch_rows.extend(rehearsal_sample[:rehearsal_n])
            rng.shuffle(epoch_rows)

            packed_items: list[tuple[list[int], list[int]]] = []
            for row in epoch_rows:
                prompt_text, completion_text = _render_prompt_and_completion(row)
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)
                input_ids, prompt_len = _pack_prompt_and_completion_ids(
                    prompt_ids, comp_ids, max_seq_len=config.max_seq_len
                )
                labels = ([-100] * prompt_len) + input_ids[prompt_len:]
                if any(tok != -100 for tok in labels):
                    packed_items.append((input_ids, labels))

            # Length-bucketed mini-batching minimizes wasted padding while keeping randomized batch order
            batches: list[list[tuple[list[int], list[int]]]] = []
            bucket_size = batch_sz * 16
            for b_start in range(0, len(packed_items), bucket_size):
                bucket = packed_items[b_start : b_start + bucket_size]
                bucket.sort(key=lambda pair: len(pair[0]))
                for i in range(0, len(bucket), batch_sz):
                    batches.append(bucket[i : i + batch_sz])
            rng.shuffle(batches)

            for batch in batches:
                max_len = max(len(ids) for ids, _ in batch)
                inp_rows: list[list[int]] = []
                lbl_rows: list[list[int]] = []
                mask_rows: list[list[int]] = []
                for ids, lbls in batch:
                    pad_n = max_len - len(ids)
                    inp_rows.append(ids + ([pad_id] * pad_n))
                    lbl_rows.append(lbls + ([-100] * pad_n))
                    mask_rows.append(([1] * len(ids)) + ([0] * pad_n))
                    total_tokens += len(ids)

                inp_t = torch.tensor(inp_rows, dtype=torch.long, device=device)
                lbl_t = torch.tensor(lbl_rows, dtype=torch.long, device=device)
                mask_t = torch.tensor(mask_rows, dtype=torch.long, device=device)
                out = model(input_ids=inp_t, attention_mask=mask_t, labels=lbl_t)
                loss = out.loss / float(grad_acc)
                loss.backward()
                losses.append(float(out.loss.detach().cpu().item()))
                seen += len(batch)
                micro_batches += 1

                if micro_batches % grad_acc == 0 or seen >= total_examples:
                    lr_now = _cosine_lr(stage_opt_step, est_steps, config.learning_rate, config.warmup_ratio)
                    for group in optimizer.param_groups:
                        group["lr"] = lr_now
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    stage_opt_step += 1
                    global_step += 1

                frac = seen / float(total_examples)
                for target_frac in config.dose_checkpoints:
                    if target_frac not in saved_fractions and frac >= target_frac:
                        saved_fractions.add(target_frac)
                        pct = round(target_frac * 100)
                        ckpt_dir = out_dir / "checkpoints" / f"{stage_name}_dose_{pct:03d}"
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(ckpt_dir))
                        if orig_special_slice is not None and embed_layer is not None:
                            _save_special_embed_delta(embed_layer, orig_special_slice, ckpt_dir)

        if micro_batches % grad_acc != 0 and seen > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            stage_opt_step += 1
            global_step += 1

        if seen == 0:
            raise RuntimeError(
                f"Stage {stage_name!r} trained 0 examples; increase max_seq_len (currently {config.max_seq_len})."
            )
        stage_summaries.append(
            {
                "stage": stage_name,
                "examples_trained": seen,
                "optimizer_steps": stage_opt_step,
                "mean_loss": round(sum(losses) / max(1, len(losses)), 6),
                "first_10_mean_loss": round(sum(losses[:10]) / max(1, len(losses[:10])), 6),
                "last_10_mean_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 6),
                "final_loss": round(losses[-1], 6) if losses else None,
            }
        )

    final_adapter_dir = out_dir / "adapter_final"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    special_meta: dict[str, Any] = {}
    if orig_special_slice is not None and embed_layer is not None:
        special_meta = _save_special_embed_delta(embed_layer, orig_special_slice, final_adapter_dir)
    if embed_hook_handle is not None:
        embed_hook_handle.remove()

    wall_s = time.perf_counter() - t_start
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    receipt: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_sft.receipt.v1",
        "plan_sha256": plan["plan_sha256"],
        "device": str(device),
        "global_optimizer_steps": global_step,
        "total_tokens_seen": total_tokens,
        "wall_seconds": round(wall_s, 2),
        "tokens_per_second": round(total_tokens / max(0.01, wall_s), 2),
        "peak_vram_mib": peak_vram_mib,
        "special_embed_stats": special_meta,
        "stages": stage_summaries,
        "adapter_dir": str(final_adapter_dir),
        "weights_loaded": True,
        "promotion_authorized": False,
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    (out_dir / "training_receipt.json").write_text(receipt_text, encoding="utf-8")
    return receipt


def evaluate_hf_model(
    *,
    model_path: str,
    eval_jsonl: Path,
    out_dir: Path,
    adapter_path: str | None = None,
    persona_vector_jsonl: Path | None = None,
    max_new_tokens: int = 160,
    strip_system_prompt: bool = False,
    bf16: bool = True,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Deterministically evaluate a local HF checkpoint (+ optional Goblin LoRA) on GoblinBench holdout."""
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("evaluate_hf_model requires torch and transformers.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=local_files_only, dtype=dtype
    ).to(device)

    special_delta_applied = False
    if adapter_path:
        from peft import PeftModel

        adapter_dir = Path(adapter_path)
        special_delta_applied = _apply_special_embed_delta(model, adapter_dir)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
    model.eval()
    model.config.use_cache = True

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [int(tokenizer.eos_token_id)]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    rows = _load_jsonl(eval_jsonl)
    sections: dict[str, list[dict[str, Any]]] = defaultdict(list)
    generations: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for row in rows:
            prompt_text, _ = _render_prompt_and_completion(row, strip_system_prompt=strip_system_prompt)
            inp_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            inp_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
            attn_mask = torch.ones_like(inp_t)
            t0 = time.perf_counter()
            gen_out = model.generate(
                input_ids=inp_t,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=int(tokenizer.pad_token_id),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            new_tokens = gen_out[0, len(inp_ids) :].tolist()
            reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            for stop_tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                if stop_tok in reply:
                    reply = reply.split(stop_tok, 1)[0].strip()

            scored_row = dict(row)
            scored_row["response"] = reply
            if "narration" in scored_row:
                scored_row["narration"] = reply or "empty"
            scored_row["latency_ms"] = round(elapsed_ms, 2)
            generations.append(scored_row)
            sections[str(row.get("eval_section", "style"))].append(scored_row)

        # Optional residual-stream Persona-Vector & Assistant-Axis separation probe
        persona_probe: dict[str, Any] = {}
        if persona_vector_jsonl is not None and persona_vector_jsonl.is_file():
            pv_rows = _load_jsonl(persona_vector_jsonl)
            axis_norms: dict[str, list[float]] = defaultdict(list)
            axis_cos: dict[str, list[float]] = defaultdict(list)
            for pv in pv_rows:
                neg_str = f"<|im_start|>user\n{pv['negative_prompt']}<|im_end|>\n<|im_start|>assistant\n"
                pos_str = f"<|im_start|>user\n{pv['positive_prompt']}<|im_end|>\n<|im_start|>assistant\n"
                neg_t = torch.tensor(
                    [tokenizer.encode(neg_str, add_special_tokens=False)],
                    dtype=torch.long,
                    device=device,
                )
                pos_t = torch.tensor(
                    [tokenizer.encode(pos_str, add_special_tokens=False)],
                    dtype=torch.long,
                    device=device,
                )
                h_neg = model(input_ids=neg_t, output_hidden_states=True).hidden_states
                h_pos = model(input_ids=pos_t, output_hidden_states=True).hidden_states
                mid_idx = len(h_neg) // 2
                v_neg = h_neg[mid_idx][0, -1, :].float()
                v_pos = h_pos[mid_idx][0, -1, :].float()
                diff_norm = float((v_pos - v_neg).norm().item())
                cos_val = float(F.cosine_similarity(v_pos.unsqueeze(0), v_neg.unsqueeze(0)).item())
                axis_norms[str(pv["axis"])].append(diff_norm)
                axis_cos[str(pv["axis"])].append(cos_val)
            persona_probe = {
                axis: {
                    "mean_midlayer_l2_separation": round(sum(vals) / len(vals), 4),
                    "mean_midlayer_cosine": round(sum(axis_cos[axis]) / len(axis_cos[axis]), 6),
                }
                for axis, vals in sorted(axis_norms.items())
            }

    certification = certify_goblin_candidate(
        style_records=sections["style"],
        grounding_records=sections["grounding"],
        verdict_records=sections["verdict"],
        override_records=sections["override"],
        repair_records=sections["repair"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "generations.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for item in generations:
            handle.write(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n")

    scorecard: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_bench.hf_eval.v1",
        "model_label": Path(model_path).name,
        "adapter_label": Path(adapter_path).name if adapter_path else "base_unadapted",
        "special_embed_delta_applied": special_delta_applied,
        "strip_system_prompt": strip_system_prompt,
        "rows_evaluated": len(generations),
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "persona_vector_probe": persona_probe,
        "certification": certification,
    }
    scorecard["scorecard_sha256"] = sha256_json(scorecard)
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return scorecard


def run_anchored_dpo_from_sft(
    *,
    model_path: str,
    sft_adapter_dir: Path,
    corpus_dir: Path,
    out_dir: Path,
    epochs: int = 2,
    beta: float = 0.1,
    learning_rate: float = 3e-5,
    rpo_alpha: float = 0.25,
    anchor_sft_weight: float = 0.0,
    grad_accum: int = 2,
    max_seq_len: int = 1536,
    seed: int = 17,
    bf16: bool = True,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Run true pi_SFT-referenced Anchored DPO (RPO + optional grounding/action SFT anchor) from an SFT adapter."""
    import shutil

    try:
        import torch
        import torch.nn.functional as F
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("run_anchored_dpo_from_sft requires torch, transformers, and peft.") from exc

    t_start = time.perf_counter()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=local_files_only, dtype=dtype
    ).to(device)
    base_model.config.use_cache = False
    special_applied = _apply_special_embed_delta(base_model, sft_adapter_dir)

    # Load SFT adapter twice: trainable "default" policy + frozen "sft_ref" reference (true pi_ref == pi_SFT)
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), adapter_name="default", is_trainable=True)
    model.load_adapter(str(sft_adapter_dir), adapter_name="sft_ref", is_trainable=False)
    for name, param in model.named_parameters():
        param.requires_grad = (".default." in name) and ("sft_ref" not in name)
    model.set_adapter("default")
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found in default LoRA adapter for anchored DPO.")
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)

    dpo_file = corpus_dir / "goblin_dpo_pairs_train.jsonl"
    dpo_rows = _load_jsonl(dpo_file)
    anchor_pool: list[dict[str, Any]] = []
    if anchor_sft_weight > 0.0:
        prose_train = corpus_dir / "goblin_sft_prose_train.jsonl"
        action_train = corpus_dir / "goblin_sft_action_train.jsonl"
        if prose_train.is_file():
            anchor_pool.extend(
                r for r in _load_jsonl(prose_train) if r.get("lane") == "receipt_chronicle_narration"
            )
        if action_train.is_file():
            anchor_pool.extend(_load_jsonl(action_train)[:160])

    rng = random.Random(seed)
    dpo_losses: list[float] = []
    margins: list[float] = []
    chosen_deltas: list[float] = []
    chosen_nlls: list[float] = []
    anchor_nlls: list[float] = []
    optimizer.zero_grad(set_to_none=True)

    seen = 0
    opt_steps = 0
    total_dpo = max(1, len(dpo_rows) * epochs)
    grad_acc = max(1, int(grad_accum))

    for _ep in range(epochs):
        shuffled = list(dpo_rows)
        rng.shuffle(shuffled)
        for row in shuffled:
            prompt_s = _render_dpo_prompt(row)
            chosen_s = str(row["chosen"])
            rejected_s = str(row["rejected"])
            with torch.no_grad():
                model.set_adapter("sft_ref")
                ref_c, _ = _completion_logprob_and_nll(
                    model, tokenizer, prompt_s, chosen_s, max_seq_len=max_seq_len, device=device
                )
                ref_r, _ = _completion_logprob_and_nll(
                    model, tokenizer, prompt_s, rejected_s, max_seq_len=max_seq_len, device=device
                )
            model.set_adapter("default")
            pol_c, chosen_nll = _completion_logprob_and_nll(
                model, tokenizer, prompt_s, chosen_s, max_seq_len=max_seq_len, device=device
            )
            pol_r, _ = _completion_logprob_and_nll(
                model, tokenizer, prompt_s, rejected_s, max_seq_len=max_seq_len, device=device
            )
            margin = (pol_c - ref_c) - (pol_r - ref_r)
            loss = -F.logsigmoid(beta * margin) + (rpo_alpha * chosen_nll)
            (loss / float(grad_acc)).backward()

            dpo_losses.append(float(loss.detach().cpu().item()))
            margins.append(float(margin.detach().cpu().item()))
            chosen_deltas.append(float((pol_c - ref_c).detach().cpu().item()))
            chosen_nlls.append(float(chosen_nll.detach().cpu().item()))

            if anchor_sft_weight > 0.0 and anchor_pool:
                a_row = anchor_pool[rng.randrange(len(anchor_pool))]
                a_prompt, a_comp = _render_prompt_and_completion(a_row)
                _, a_nll = _completion_logprob_and_nll(
                    model,
                    tokenizer,
                    a_prompt,
                    a_comp.removesuffix("<|im_end|>"),
                    max_seq_len=max_seq_len,
                    device=device,
                )
                ((anchor_sft_weight * a_nll) / float(grad_acc)).backward()
                anchor_nlls.append(float(a_nll.detach().cpu().item()))

            seen += 1
            if seen % grad_acc == 0 or seen == total_dpo:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

    model.set_adapter("default")
    model.delete_adapter("sft_ref")
    out_dir.mkdir(parents=True, exist_ok=True)
    final_adapter_dir = out_dir / "adapter_final"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    src_delta = sft_adapter_dir / "special_embed_delta.pt"
    if src_delta.is_file():
        shutil.copy2(src_delta, final_adapter_dir / "special_embed_delta.pt")

    wall_s = time.perf_counter() - t_start
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    receipt: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_anchored_dpo.receipt.v1",
        "reference_policy": "frozen_sft_adapter",
        "special_embed_delta_applied": special_applied,
        "dpo_dataset_sha256": sha256_file(dpo_file),
        "epochs": epochs,
        "beta": beta,
        "learning_rate": learning_rate,
        "rpo_alpha": rpo_alpha,
        "anchor_sft_weight": anchor_sft_weight,
        "anchor_pool_size": len(anchor_pool),
        "pairs_trained": seen,
        "optimizer_steps": opt_steps,
        "mean_loss": round(sum(dpo_losses) / max(1, len(dpo_losses)), 6),
        "first_10_mean_margin": round(sum(margins[:10]) / max(1, len(margins[:10])), 6),
        "last_10_mean_margin": round(sum(margins[-10:]) / max(1, len(margins[-10:])), 6),
        "mean_reward_margin": round(sum(margins) / max(1, len(margins)), 6),
        "mean_chosen_lp_delta": round(sum(chosen_deltas) / max(1, len(chosen_deltas)), 6),
        "mean_chosen_nll": round(sum(chosen_nlls) / max(1, len(chosen_nlls)), 6),
        "mean_anchor_nll": round(sum(anchor_nlls) / len(anchor_nlls), 6) if anchor_nlls else None,
        "wall_seconds": round(wall_s, 2),
        "peak_vram_mib": peak_vram_mib,
        "weights_loaded": True,
        "promotion_authorized": False,
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    payload_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "anchored_dpo_receipt.json").write_bytes(payload_bytes)
    return receipt
