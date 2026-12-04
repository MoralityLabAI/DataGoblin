"""Close the state-reset and projection controls on the recovered Aleph continuations."""

import json
import resource
import sys
import time
from pathlib import Path

import torch
from Agonist.bpd_infer import backend as native
from Agonist.bpd_infer.algebra import StateSpaceSpec
from research_gym.nocot_recurrence_01.adapters_dg import OPTIONS, _jsonable, _roots
from research_gym.nocot_recurrence_01.native_contract import object_hash, tensor_state_hash


@torch.inference_mode()
def main(seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous = json.loads(Path("previous/capture.json").read_text())["stages"][-1]
    saved = torch.load("previous/continued.pt", weights_only=True)
    model = native.build_tiny_native_aleph(
        width=32, vocab=64, core_ff=saved["state_dict"]["blocks.1.up.weight"].shape[0], seed=seed, dtype=torch.float32
    )
    model.load_state_dict(saved["state_dict"])
    assert tensor_state_hash(model) == previous["checkpoint_sha256"]
    factor = native.BPDCalibrationArtifact(**saved["factor"])
    assert object_hash(_jsonable(factor)) == previous["factor_sha256"]
    spec = StateSpaceSpec.tiny_aleph(width=32, vocab=64)
    backend = native.AgonistBPDInferenceBackend(model, spec, dtype=torch.float32)
    used = set()
    for name, stream, count in [
        ("training", 27001, 32),
        ("calibration", 27002, 8),
        ("development", 27003, 16),
        ("continuation_train", 83001, 1024),
        ("calibration", 83002, 32),
        ("qualify", 83003, 64),
    ]:
        _roots(name, stream, count, used)
    dev = [r for r in _roots("development", 83004, 64, used) if r["domain"] in previous["gate"]["qualified"]]
    truth = {(r["root"], r["depth"]): r["prediction"] for r in previous["rows"] if r["arm"] == "baseline"}
    assert len(truth) == len(dev) * 7
    q = factor.bpd_basis
    basis = {
        "hard_keep": q,
        "hard_ablate": q,
        "hard_random": factor.random_basis,
        "hard_random_ablate": factor.random_basis,
        "hard_svd": factor.svd_basis,
        "hard_shift": q.roll(1, 0),
        "basis_rotated": q @ torch.linalg.qr(torch.randn(4, 4, generator=torch.Generator().manual_seed(711))).Q,
    }
    rows = []
    calls = []
    handles = [b.register_forward_hook(lambda *_, slot=i: calls.append(slot)) for i, b in enumerate(model.blocks)]
    for r in dev:
        tokens = torch.tensor([r["token_ids"]])
        seq = tokens.shape[1]
        for arm in [*basis, "rescaled_keep", "reconstruction", "sham", "reset", "adaptive"]:
            for depth in (1, 2, 3, 4, 6, 8, 16):
                calls.clear()
                start = time.perf_counter()
                state = model.embed(tokens)
                state, _ = model.blocks[0](state, start_pos=0, kv_cache=None)
                initial = state
                for k in range(1, depth + 1):
                    before = initial if arm == "reset" else state
                    state = before
                    for layer in range(spec.core_start, spec.core_end):
                        state, _ = model.blocks[layer](state, start_pos=0, kv_cache=None)
                    delta = state - before
                    if arm in basis:
                        b = basis[arm]
                        selected = (delta @ b) @ b.T
                        state = before + (delta - selected if "ablate" in arm else selected)
                    elif arm in ("reconstruction", "sham", "rescaled_keep"):
                        scale = torch.arange(1, 5)
                        selected = (
                            (delta @ (q * scale)) @ (q / scale).T if arm == "rescaled_keep" else (delta @ q) @ q.T
                        )
                        state = before + (selected if arm == "rescaled_keep" else selected + (delta - selected))
                    if arm == "adaptive" or k == depth:
                        shell, _ = backend._run_exit_shell(state)
                        logits = backend._readout_logits(shell)[OPTIONS]
                        margin = logits.topk(2).values.diff().abs().item()
                        if arm == "adaptive" and margin >= factor.confidence_margin_threshold:
                            break
                elapsed = (time.perf_counter() - start) * 1000
                pred = logits.argmax().item()
                if arm in ("sham", "reconstruction", "reset"):
                    assert pred == truth[r["root_id"], 1 if arm == "reset" else depth]
                # Projection and readout costs are separate from block-only matrix FLOPs.
                flops = sum(
                    2 * seq * sum(m.weight.numel() for m in model.blocks[i].modules() if isinstance(m, torch.nn.Linear))
                    + 4 * seq * seq * 32
                    for i in calls
                )
                rows.append(
                    dict(
                        root=r["root_id"],
                        arm=arm,
                        depth=depth,
                        correct=pred == r["target"],
                        prediction=pred,
                        target=r["target"],
                        visits=len(calls),
                        generated_tokens=0,
                        latency_ms=elapsed,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        core_matmul_flops=flops,
                        retained_rank=4 if arm in basis or arm == "rescaled_keep" else None,
                    )
                )
    for h in handles:
        h.remove()
    assert tensor_state_hash(model) == previous["checkpoint_sha256"]
    Path("capture/extra.json").write_text(
        json.dumps(
            dict(
                checkpoint="Aleph/continued/synthetic_indexed_recall7",
                seed=seed,
                checkpoint_sha256=previous["checkpoint_sha256"],
                source_factor=previous["factor_sha256"],
                rows=rows,
            )
        )
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
