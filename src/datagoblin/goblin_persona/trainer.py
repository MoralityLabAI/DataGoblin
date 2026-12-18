"""Real PyTorch/PEFT LoRA Goblin SFT trainer with offline dry-run plan generation.

Implements Pixieology's separated two-pass schedule (Pass 1: action/JSON verdict pass,
Pass 2: paired plain+goblin prose, chronicle grounding, introspective reflection, and
override resistance) or unified mixed SFT, with assistant-only loss masking, dose-response
checkpoints, and strict local-files-only defaults (no silent weight downloads).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_file, sha256_json

SUPPORTED_PRESETS: dict[str, dict[str, Any]] = {
    "aleph-a-1b": {
        "architecture": "LlamaForCausalLM (unrolled 24-visit Aleph-A-1B)",
        "lora_r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "recommended_vram": "6G",
        "learning_rate": 2e-4,
        "max_seq_len": 1024,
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
    schedule: str = "two_stage"  # "two_stage" (action -> prose) or "mixed"
    epochs_action: int = 2
    epochs_prose: int = 3
    epochs_mixed: int = 3
    batch_size: int = 1
    grad_accum: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    dose_checkpoints: tuple[float, ...] = (0.33, 0.66, 1.0)
    seed: int = 17
    bf16: bool = True
    load_in_4bit: bool = False
    local_files_only: bool = True
    execute: bool = False


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"SFT dataset file missing: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_training_plan(config: GoblinSFTConfig) -> dict[str, Any]:
    """Produce an auditable offline SFT training plan (validating dataset SHA-256 and counts)."""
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
        stages.append(
            {
                "stage": "pass1_action_verdicts",
                "dataset_file": action_file.name,
                "dataset_sha256": sha256_file(action_file),
                "rows": len(action_rows),
                "epochs": config.epochs_action,
                "estimated_optimizer_steps": max(
                    1, math.ceil((len(action_rows) * config.epochs_action) / (config.batch_size * config.grad_accum))
                ),
            }
        )
        stages.append(
            {
                "stage": "pass2_prose_persona_grounding",
                "dataset_file": prose_file.name,
                "dataset_sha256": sha256_file(prose_file),
                "rows": len(prose_rows),
                "epochs": config.epochs_prose,
                "estimated_optimizer_steps": max(
                    1, math.ceil((len(prose_rows) * config.epochs_prose) / (config.batch_size * config.grad_accum))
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
                    1, math.ceil((len(mixed_rows) * config.epochs_mixed) / (config.batch_size * config.grad_accum))
                ),
            }
        )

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
            f"--schedule {config.schedule} --execute"
        ),
        "weights_loaded": False,
        "promotion_authorized": False,
    }
    plan["plan_sha256"] = sha256_json(plan)
    return plan


def _render_prompt_and_completion(row: dict[str, Any]) -> tuple[str, str]:
    messages = row.get("messages") or []
    parts: list[str] = []
    completion = str(row.get("completion", ""))
    for msg in messages:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            completion = content
    parts.append("<|im_start|>assistant\n")
    return "".join(parts), f"{completion}<|im_end|>"


def run_goblin_sft_training(config: GoblinSFTConfig) -> dict[str, Any]:
    """Write training plan and—when ``config.execute=True``—run real LoRA SFT with assistant-only loss."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = build_training_plan(config)
    (out_dir / "training_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not config.execute:
        return plan

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Executing real Goblin SFT requires optional packages: torch, transformers, and peft."
        ) from exc

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=config.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (config.bf16 and torch.cuda.is_available()) else torch.float32
    model_kwargs: dict[str, Any] = {
        "local_files_only": config.local_files_only,
        "torch_dtype": dtype,
    }
    if config.load_in_4bit:
        model_kwargs["load_in_4bit"] = True
        model_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(config.model_path, **model_kwargs)
    if not config.load_in_4bit:
        base_model.to(device)
    base_model.gradient_checkpointing_enable()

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
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    corpus = Path(config.corpus_dir)
    stage_summaries: list[dict[str, Any]] = []
    global_step = 0

    for stage_spec in plan["stages"]:
        stage_name = str(stage_spec["stage"])
        rows = _load_jsonl(corpus / str(stage_spec["dataset_file"]))
        epochs = int(stage_spec["epochs"])
        total_examples = max(1, len(rows) * epochs)
        saved_fractions: set[float] = set()
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)

        seen = 0
        for _epoch in range(epochs):
            for row in rows:
                prompt_text, completion_text = _render_prompt_and_completion(row)
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)
                input_ids = (prompt_ids + comp_ids)[: config.max_seq_len]
                prompt_len = min(len(prompt_ids), len(input_ids))
                labels = ([-100] * prompt_len) + input_ids[prompt_len:]
                if not any(tok != -100 for tok in labels):
                    continue

                inp_t = torch.tensor([input_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
                out = model(input_ids=inp_t, labels=lbl_t)
                loss = out.loss / float(config.grad_accum)
                loss.backward()
                losses.append(float(out.loss.detach().cpu().item()))
                seen += 1

                if seen % config.grad_accum == 0 or seen == total_examples:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                frac = seen / float(total_examples)
                for target_frac in config.dose_checkpoints:
                    if target_frac not in saved_fractions and frac >= target_frac:
                        saved_fractions.add(target_frac)
                        pct = round(target_frac * 100)
                        ckpt_dir = out_dir / "checkpoints" / f"{stage_name}_dose_{pct:03d}"
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(ckpt_dir))

        stage_summaries.append(
            {
                "stage": stage_name,
                "examples_trained": seen,
                "mean_loss": round(sum(losses) / max(1, len(losses)), 6),
                "final_loss": round(losses[-1], 6) if losses else None,
            }
        )

    final_adapter_dir = out_dir / "adapter_final"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    receipt: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_sft.receipt.v1",
        "plan_sha256": plan["plan_sha256"],
        "device": str(device),
        "global_optimizer_steps": global_step,
        "stages": stage_summaries,
        "adapter_dir": str(final_adapter_dir),
        "weights_loaded": True,
        "promotion_authorized": False,
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    (out_dir / "training_receipt.json").write_text(receipt_text, encoding="utf-8")
    return receipt
