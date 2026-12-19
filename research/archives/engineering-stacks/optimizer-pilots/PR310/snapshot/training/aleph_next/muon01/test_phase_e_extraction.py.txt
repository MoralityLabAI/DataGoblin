"""CPU unit tests for DG-CUDA-04E read-only Floodgates/BPD/VPD extraction."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

MUON01_DIR = Path(__file__).resolve().parent
if str(MUON01_DIR) not in sys.path:
    sys.path.insert(0, str(MUON01_DIR))

from phase_e_extraction import (  # noqa: E402
    ExtendedFloodgatesCollector,
    calibrate_projections,
    exact_centered_spectral_stats,
    load_inference_weights_only,
)


def _write_tiny_ckpt(ckpt_dir: Path, net: torch.nn.Module, schema: str) -> str:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    params_meta = []
    for idx, (name, p) in enumerate(net.named_parameters()):
        fname = f"p{idx:04d}.pt"
        fpath = ckpt_dir / fname
        w_cpu = p.detach().cpu().clone()
        payload = {"weight": w_cpu} if schema.endswith(".v1") else {"weight": w_cpu, "m": torch.zeros_like(w_cpu)}
        torch.save(payload, fpath)
        params_meta.append(
            {
                "name": name,
                "shape": list(p.shape),
                "file": fname,
                "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "schema": schema,
        "step": 42,
        "absolute_positions": 1024,
        "identity": {"recipe": "rec_pin", "tokenizer": "tok_pin"},
        "parameters": params_meta,
    }
    raw = json.dumps(manifest, indent=2).encode("utf-8")
    (ckpt_dir / "manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("schema", ["aleph.direct-a.continuation.v1", "aleph.direct-a.hybrid-muon.v2"])
def test_load_inference_weights_only_v1_and_v2(tmp_path: Path, schema: str) -> None:
    torch.manual_seed(0)
    src = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    dst = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    m_sha = _write_tiny_ckpt(tmp_path / "ckpt", src, schema)

    meta = load_inference_weights_only(
        tmp_path / "ckpt",
        dst,
        expected_manifest_sha256=m_sha,
        expected_recipe_sha256="rec_pin",
        expected_tokenizer_sha256="tok_pin",
    )
    assert meta["schema"] == schema
    assert meta["parameter_count"] == 4
    for p1, p2 in zip(src.parameters(), dst.parameters(), strict=True):
        assert torch.allclose(p1, p2)

    # Corrupt shard must fail hash verification
    (tmp_path / "ckpt" / "p0000.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="shard sha256 mismatch"):
        load_inference_weights_only(
            tmp_path / "ckpt",
            dst,
            expected_manifest_sha256=m_sha,
            expected_recipe_sha256="rec_pin",
            expected_tokenizer_sha256="tok_pin",
        )


def test_projection_calibration_and_e3_split_alignment() -> None:
    gen = torch.Generator().manual_seed(7)
    x0 = torch.randn((128, 64), generator=gen)
    x5_v1 = torch.randn((128, 64), generator=gen)
    x5_v2 = x5_v1 + 0.3 * torch.randn((128, 64), generator=gen)
    ex = exact_centered_spectral_stats(x0)
    assert ex["trace_exact"] > 0.0 and ex["eff_rank_exact"] > 1.0

    calib = calibrate_projections({(0, 1): x0, (5, 1): x5_v1, (5, 2): x5_v2}, ks=(16, 32, 64))
    assert calib["exact_b5_paired_cosine"] is not None
    assert calib["calibration_by_k"]["64"]["mean_trace_rel_error"] < 0.5

    # Test ExtendedFloodgatesCollector displacement & E3 split-half alignment on planted direction
    col = ExtendedFloodgatesCollector(sketch_dim=32, track_e3_stats=True)
    true_dir = torch.zeros(64)
    true_dir[0] = 1.0
    for split_tag in ("discovery", "validation"):
        h1 = torch.randn((1, 32, 64), generator=gen)
        pos_m = torch.zeros((1, 32), dtype=torch.bool)
        neg_m = torch.zeros((1, 32), dtype=torch.bool)
        pos_m[0, :16] = True
        neg_m[0, 16:] = True
        h2 = h1.clone()
        h2[0, :16] += 2.0 * true_dir
        h2[0, 16:] -= 2.0 * true_dir
        col.begin_forward(
            mask=torch.ones((1, 32), dtype=torch.bool), split_tag=split_tag, pos_mask=pos_m, neg_mask=neg_m
        )
        col.observe(1, h1)
        col.observe(1, h2)
    disp = col.normalized_visit_displacement()
    assert 1 in disp and disp[1] > 0.0
    summary, basis = col.export_e3_directions()
    assert "bpd_core_b1_delta" in summary
    assert summary["bpd_core_b1_delta"]["split_half_cosine"] > 0.9
    assert basis["bpd_core_b1_delta"].shape == (64,)
