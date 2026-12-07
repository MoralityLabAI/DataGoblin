"""Verify NativeAlephModel parity against exported HF LlamaForCausalLM (aleph-100m-export)."""

from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

from goblin_adapter import load_native_aleph


def test_aleph_100m_parity():
    native_p = Path(r"C:\Users\patri\aleph-100m-export\native\model.safetensors")
    llama_dir = Path(r"C:\Users\patri\aleph-100m-export\llama24")
    if not native_p.exists() or not llama_dir.exists():
        print("SKIP: aleph-100m-export not present")
        return

    model, tok = load_native_aleph(native_p, tokenizer_dir=llama_dir, device="cuda", dtype=torch.bfloat16)
    hf = AutoModelForCausalLM.from_pretrained(str(llama_dir), dtype=torch.bfloat16, device_map="cuda")
    hf.eval()

    ids = tok("def add(a, b):\n    return a + b\n", return_tensors="pt")["input_ids"].to("cuda")
    with torch.inference_mode():
        z_nat = model(ids).float()
        z_hf = hf(ids).logits.float()

    mean_abs = (z_nat - z_hf).abs().mean().item()
    argmax_match = (z_nat.argmax(-1) == z_hf.argmax(-1)).float().mean().item()
    print(f"Aleph 100M parity: mean_abs={mean_abs:.5f}, argmax_match={argmax_match:.4f}")
    assert mean_abs < 0.05 and argmax_match >= 0.95, f"Parity mismatch: {mean_abs}, {argmax_match}"
    g_uncached = model.generate_greedy(ids, max_new_tokens=16, r=2, use_kv_cache=False)
    g_cached = model.generate_greedy(ids, max_new_tokens=16, r=2, use_kv_cache=True)
    assert torch.equal(g_uncached, g_cached), f"KV cache generate mismatch: {g_uncached} vs {g_cached}"
    print("PASS: test_aleph_100m_parity (+ KV cache generate parity)")


if __name__ == "__main__":
    test_aleph_100m_parity()
