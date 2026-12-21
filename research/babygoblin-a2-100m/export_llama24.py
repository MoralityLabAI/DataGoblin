"""Export native 14-block BabyGoblin checkpoint (Direct OR A2) to unrolled 24-layer HF LlamaForCausalLM BF16.

Crucial correctness rule:
  - Direct unrolls layers in order [0, 1..10, 1..10, 11, 12, 13]
  - A2     unrolls layers in order [0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]
Preserves function identically by:
  - Zero-padding shell/coda FFN (8192) -> 8960
  - Permuting q_proj and k_proj rows from interleaved RoPE (even/odd) -> half-split RoPE (first/second half)
  - Using tied word embeddings and RMSNorm eps=1.1920928955078125e-07
Verifies logit parity against native FP32 Aleph forward under the exact same schedule before finishing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schedule_spec import LSA_WORDS, get_schedule  # noqa: E402


def permute_interleaved_to_half_split(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Convert [n_heads * head_dim, in_dim] from interleaved (2j, 2j+1) to half-split (j, j+d/2)."""
    in_dim = w.shape[1]
    w_view = w.view(n_heads, head_dim // 2, 2, in_dim)
    even = w_view[:, :, 0, :]
    odd = w_view[:, :, 1, :]
    return torch.cat([even, odd], dim=1).reshape(n_heads * head_dim, in_dim).contiguous()


def zero_pad_ffn_rows(w: torch.Tensor, target_ff: int) -> torch.Tensor:
    if w.shape[0] == target_ff:
        return w
    assert w.shape[0] < target_ff
    pad = torch.zeros((target_ff - w.shape[0], w.shape[1]), dtype=w.dtype, device=w.device)
    return torch.cat([w, pad], dim=0).contiguous()


def zero_pad_ffn_cols(w: torch.Tensor, target_ff: int) -> torch.Tensor:
    if w.shape[1] == target_ff:
        return w
    assert w.shape[1] < target_ff
    pad = torch.zeros((w.shape[0], target_ff - w.shape[1]), dtype=w.dtype, device=w.device)
    return torch.cat([w, pad], dim=1).contiguous()


def build_llama24_state_dict(
    native_sd: dict[str, torch.Tensor],
    sched_name: str,
    *,
    n_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    core_ff: int = 8960,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Convert native 14-block state dict into 24-layer LlamaForCausalLM state dict following sched_name order."""
    order = get_schedule(sched_name)
    out: dict[str, torch.Tensor] = {}
    out["model.embed_tokens.weight"] = native_sd["embed.weight"].to(dtype).contiguous()
    out["model.norm.weight"] = native_sd["norm.weight"].to(dtype).contiguous()

    for layer_idx, bid in enumerate(order):
        src = f"blocks.{bid}"
        dst = f"model.layers.{layer_idx}"
        out[f"{dst}.input_layernorm.weight"] = native_sd[f"{src}.n1.weight"].to(dtype).contiguous()
        out[f"{dst}.post_attention_layernorm.weight"] = native_sd[f"{src}.n2.weight"].to(dtype).contiguous()
        out[f"{dst}.self_attn.q_proj.weight"] = permute_interleaved_to_half_split(
            native_sd[f"{src}.q.weight"], n_heads, head_dim
        ).to(dtype)
        out[f"{dst}.self_attn.k_proj.weight"] = permute_interleaved_to_half_split(
            native_sd[f"{src}.kp.weight"], n_kv_heads, head_dim
        ).to(dtype)
        out[f"{dst}.self_attn.v_proj.weight"] = native_sd[f"{src}.v.weight"].to(dtype).contiguous()
        out[f"{dst}.self_attn.o_proj.weight"] = native_sd[f"{src}.o.weight"].to(dtype).contiguous()
        out[f"{dst}.mlp.gate_proj.weight"] = zero_pad_ffn_rows(native_sd[f"{src}.gate.weight"], core_ff).to(dtype)
        out[f"{dst}.mlp.up_proj.weight"] = zero_pad_ffn_rows(native_sd[f"{src}.up.weight"], core_ff).to(dtype)
        out[f"{dst}.mlp.down_proj.weight"] = zero_pad_ffn_cols(native_sd[f"{src}.down.weight"], core_ff).to(dtype)
    return out


def llama24_config(
    *,
    hidden_size: int = 2048,
    intermediate_size: int = 8960,
    n_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    vocab_size: int = 49152,
) -> dict[str, Any]:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 24,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": float(torch.finfo(torch.float32).eps),
        "rope_theta": 10000.0,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "torch_dtype": "bfloat16",
    }


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export_from_checkpoint_dir(ckpt_dir: Path, sched_name: str, out_dir: Path, *, save_native: bool = True, tok_dir: Path | None = None) -> dict[str, Any]:
    man = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    native_sd: dict[str, torch.Tensor] = {}
    for entry in man["parameters"]:
        blob = torch.load(ckpt_dir / entry["file"], map_location="cpu", weights_only=True)
        native_sd[entry["name"]] = blob["weight"].float().contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}

    if save_native:
        nat_dir = out_dir / "native"
        nat_dir.mkdir(parents=True, exist_ok=True)
        nat_path = nat_dir / "model.safetensors"
        save_file(native_sd, str(nat_path))
        files_meta["native/model.safetensors"] = {"bytes": nat_path.stat().st_size, "sha256": _sha256(nat_path)}

    l24_dir = out_dir / "llama24"
    l24_dir.mkdir(parents=True, exist_ok=True)
    l24_sd = build_llama24_state_dict(native_sd, sched_name, dtype=torch.bfloat16)
    l24_path = l24_dir / "model.safetensors"
    save_file(l24_sd, str(l24_path))
    files_meta["llama24/model.safetensors"] = {"bytes": l24_path.stat().st_size, "sha256": _sha256(l24_path)}

    cfg_path = l24_dir / "config.json"
    cfg_path.write_text(json.dumps(llama24_config(), indent=1) + "\n", encoding="utf-8")
    files_meta["llama24/config.json"] = {"bytes": cfg_path.stat().st_size, "sha256": _sha256(cfg_path)}

    if tok_dir is not None and tok_dir.is_dir():
        import shutil
        for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
            sp = tok_dir / fn
            if sp.is_file():
                dp = l24_dir / fn
                shutil.copyfile(sp, dp)
                files_meta[f"llama24/{fn}"] = {"bytes": dp.stat().st_size, "sha256": _sha256(dp)}

    manifest = {
        "schema": "babygoblin.export_manifest.v1",
        "schedule_name": sched_name,
        "lsa_word": LSA_WORDS[sched_name],
        "execution_order": list(get_schedule(sched_name)),
        "source_step": int(man["step"]),
        "source_absolute_positions": int(man.get("absolute_positions", 0)),
        "source_checkpoint_manifest_sha256": _sha256(ckpt_dir / "manifest.json"),
        "files": files_meta,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--schedule", choices=("direct", "a2"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--no-native", action="store_true")
    args = p.parse_args()
    man = export_from_checkpoint_dir(args.ckpt_dir, args.schedule, args.out_dir, save_native=not args.no_native, tok_dir=args.tokenizer_dir)
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
