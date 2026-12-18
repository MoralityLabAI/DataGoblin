"""Qualify separately on the two tasks supported by the archived native Aleph head."""

import dataclasses
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import torch
from Agonist.bpd_infer import backend as native
from Agonist.bpd_infer.algebra import (
    BlockOperatorSpec,
    ComponentSelectionSpec,
    LoopScheduleAlgebra,
    StateSpaceSpec,
    StoppingSpec,
)
from research_gym.nocot_recurrence_01.adapters_dg import ARMS, DOMAINS, OPTIONS, _jsonable, _roots, _train_native
from research_gym.nocot_recurrence_01.native_contract import object_hash, tensor_state_hash


def score_gate(backend, roots):
    rows = []
    for r in roots:
        logits, _, _ = backend.forward_cold_k(r["token_ids"], 2)
        pred = logits[OPTIONS].argmax().item()
        rows.append(
            dict(
                root=r["root_id"], domain=r["domain"], target=r["target"], prediction=pred, correct=pred == r["target"]
            )
        )
    counts = {d: sum(r["correct"] for r in rows if r["domain"] == d) for d in DOMAINS}
    return dict(
        rows=rows,
        counts=counts,
        threshold=32,
        n_per_domain=64,
        chance=1 / 7,
        qualified=[d for d in DOMAINS if counts[d] >= 32],
    )


def main(seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out = Path("capture")
    base = Path("handoff/captures/dg_native_aleph") / f"seed-{seed}"
    meta = json.loads((base / "report.json").read_text())["metadata"]

    def load(suffix, key):
        path = base / "checkpoints" / f"dg_native_aleph_seed{seed}{suffix}.pt"
        assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == meta[key]
        return torch.load(path, weights_only=True, map_location="cpu")

    data = load("", "checkpoint_file_sha256")
    model = native.build_tiny_native_aleph(**data["model_kwargs"], dtype=torch.float32, seed=seed)
    model.load_state_dict(data["state_dict"])
    model.eval()
    assert tensor_state_hash(model) == data["tensor_state_sha256"] == meta["checkpoint_sha256"]
    spec = StateSpaceSpec.tiny_aleph(width=32, vocab=64)
    backend = native.AgonistBPDInferenceBackend(model, spec, dtype=torch.float32)
    used = set()
    train0 = _roots("training", 27001, 32, used)
    cal0 = _roots("calibration", 27002, 8, used)
    old_dev = _roots("development", 27003, 16, used)
    for k, bank in [("training", train0), ("calibration", cal0), ("development", old_dev)]:
        assert object_hash([r["root_id"] for r in bank]) == meta[k + "_root_hash"]
    train = _roots("continuation_train", 83001, 1024, used)
    cal = _roots("calibration", 83002, 32, used)
    qualification = _roots("qualify", 83003, 64, used)
    dev = _roots("development", 83004, 64, used)
    report = {"seed": seed, "original": meta, "ncri": None, "ncki": None, "stages": []}
    for stage in ["historical", "continued"]:
        if stage == "historical":
            factor_data = load("_calibration", "factor_file_sha256")
            factors = native.BPDCalibrationArtifact(**factor_data["calibration"])
            assert object_hash(_jsonable(factors)) == meta["factor_sha256"]
        else:
            _train_native(model, spec, train, steps=1024, seed=seed + 110)
            model.eval()
            factors = backend.fit_bpd_calibration(cal, depths=(1, 2, 3, 4), rank=4, seed=seed + 310)
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    factor=dataclasses.asdict(factors),
                    original=meta["checkpoint_sha256"],
                    training_hash=object_hash(train),
                ),
                out / "continued.pt",
            )
        start_hash = tensor_state_hash(model)
        gate = score_gate(backend, qualification)
        rows = []
        result = {
            "stage": stage,
            "checkpoint_sha256": start_hash,
            "factor_sha256": object_hash(_jsonable(factors)),
            "gate": gate,
            "additional_updates": 1024 if stage == "continued" else 0,
            "rows": rows,
        }
        report["stages"].append(result)
        for r in dev:
            if r["domain"] not in gate["qualified"]:
                continue
            for arm in ARMS:
                for depth in (1, 2, 3, 4, 6, 8, 16):
                    counter = []
                    hooks = [b.register_forward_hook(lambda *_, counts=counter: counts.append(1)) for b in model.blocks]
                    t = time.perf_counter()
                    if arm == "baseline":
                        logits, _, _ = backend.forward_cold_k(r["token_ids"], depth)
                    else:
                        algebra = LoopScheduleAlgebra(
                            name=arm,
                            S=spec,
                            Phi=BlockOperatorSpec(precision="float32"),
                            w=ComponentSelectionSpec(mode=arm, rank=4, alpha=0.25),
                            sigma=StoppingSpec(fixed_k=depth, max_k=depth),
                        )
                        logits = backend.forward_incremental_depths(
                            r["token_ids"], depths=(depth,), calibration=factors, algebra=algebra
                        )["logits"][depth]
                    dt = (time.perf_counter() - t) * 1000
                    for h in hooks:
                        h.remove()
                    assert len(counter) == 4 + 10 * depth
                    pred = logits[OPTIONS].argmax().item()
                    rows.append(
                        dict(
                            root=r["root_id"],
                            domain=r["domain"],
                            arm=arm,
                            depth=depth,
                            visits=len(counter),
                            generated_tokens=0,
                            target=r["target"],
                            prediction=pred,
                            correct=pred == r["target"],
                            latency_ms=dt,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        )
                    )
        assert tensor_state_hash(model) == start_hash
        (out / "capture.json").write_text(json.dumps(report))
        if len(gate["qualified"]) == len(DOMAINS):
            break


if __name__ == "__main__":
    main(int(sys.argv[1]))
