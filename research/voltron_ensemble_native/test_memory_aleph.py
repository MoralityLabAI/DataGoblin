"""Unit tests for Stage G MemoryAlephModel: disabled equivalence, causal/packed isolation, gradients, serialization, CPU/INT8 tables, incremental decoding."""

import tempfile
from pathlib import Path
import torch

from goblin_adapter import NativeAlephModel
from memory_aleph import MemoryAlephModel, quantize_causal_memory_int8


def _small_pair():
    torch.manual_seed(20261207)
    base = NativeAlephModel(width=64, vocab=128, heads=4, kv=2, shell_ff=128, core_ff=160)
    mem = MemoryAlephModel(width=64, vocab=128, heads=4, kv=2, shell_ff=128, core_ff=160, mem_rows=97, mem_dim=16, mem_loops=3)
    mem.load_state_dict(base.state_dict(), strict=False)
    base.eval()
    mem.eval()
    return base, mem


def test_disabled_equivalence():
    base, mem = _small_pair()
    ids = torch.randint(0, 128, (2, 12))
    z_base = base(ids, r=2, s=1)
    z_off, _ = mem.forward_memory_trace(ids, r=2, s=1, memory_enabled=False, thermo_enabled=False)
    torch.testing.assert_close(z_base, z_off, atol=0.0, rtol=0.0)


def test_causal_mask_and_packed_isolation():
    _, mem = _small_pair()
    ids = torch.randint(0, 128, (2, 10))
    seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]])
    z_orig, _ = mem.forward_memory_trace(ids, r=2, segments=seg, memory_enabled=True, thermo_enabled=True)

    # Mutate future tokens [6:] -> prefix [:6] logits must not change
    ids_fut = ids.clone()
    ids_fut[:, 6:] = (ids_fut[:, 6:] + 13) % 128
    z_fut, _ = mem.forward_memory_trace(ids_fut, r=2, segments=seg, memory_enabled=True, thermo_enabled=True)
    torch.testing.assert_close(z_orig[:, :6], z_fut[:, :6], atol=1e-5, rtol=1e-5)

    # Mutate segment 0 -> segment 1 logits must not change (packed-sequence isolation)
    ids_seg0 = ids.clone()
    ids_seg0[0, :4] = (ids_seg0[0, :4] + 19) % 128
    ids_seg0[1, :3] = (ids_seg0[1, :3] + 19) % 128
    z_seg0, _ = mem.forward_memory_trace(ids_seg0, r=2, segments=seg, memory_enabled=True, thermo_enabled=True)
    torch.testing.assert_close(z_orig[0, 4:], z_seg0[0, 4:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z_orig[1, 3:], z_seg0[1, 3:], atol=1e-5, rtol=1e-5)


def test_incremental_decoding_parity_and_gradients_and_serialization():
    _, mem = _small_pair()
    ids = torch.randint(0, 128, (1, 11))
    z_full, _ = mem.forward_memory_trace(ids, r=2, memory_enabled=True, thermo_enabled=True)

    st = mem.init_incremental_state()
    z_p, st = mem.forward_incremental(ids[:, :6], st, r=2, memory_enabled=True, thermo_enabled=True)
    outs = [z_p]
    for t in range(6, 11):
        zt, st = mem.forward_incremental(ids[:, t : t + 1], st, r=2, memory_enabled=True, thermo_enabled=True)
        outs.append(zt)
    z_inc = torch.cat(outs, dim=1)
    torch.testing.assert_close(z_full, z_inc, atol=1e-5, rtol=1e-5)

    # Gradient flow through CausalMemory + ThermoRouter
    mem.train()
    z_tr, _ = mem.forward_memory_trace(ids, r=2, memory_enabled=True, thermo_enabled=True)
    z_tr.pow(2).mean().backward()
    assert mem.causal_memory.tables[0].weight.grad.abs().sum() > 0
    assert mem.thermo_router.heads[1].weight.grad.abs().sum() > 0

    # Serialization roundtrip + INT8 quantization
    mem.eval()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        torch.save(mem.state_dict(), p)
        mem2 = MemoryAlephModel(width=64, vocab=128, heads=4, kv=2, shell_ff=128, core_ff=160, mem_rows=97, mem_dim=16, mem_loops=3)
        mem2.load_state_dict(torch.load(p, weights_only=True))
        mem2.eval()
        z2, _ = mem2.forward_memory_trace(ids, r=2, memory_enabled=True, thermo_enabled=True)
        torch.testing.assert_close(z_full, z2, atol=0.0, rtol=0.0)

    quantize_causal_memory_int8(mem, table_device="cpu")
    zq, _ = mem.forward_memory_trace(ids, r=2, memory_enabled=True, thermo_enabled=True)
    diff = (z_full - zq).abs().max().item()
    assert diff < 0.05, f"INT8 CausalMemory drift too high: {diff}"


if __name__ == "__main__":
    test_disabled_equivalence()
    test_causal_mask_and_packed_isolation()
    test_incremental_decoding_parity_and_gradients_and_serialization()
    print("PASS: all Stage G MemoryAlephModel unit tests")
