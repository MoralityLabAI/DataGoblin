"""Verification tests for the NMC-100M Silico Docker + straight-through launch kit."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path

import pytest

SILICO_DIR = Path(__file__).resolve().parent
TOURN_DIR = SILICO_DIR.parent

import sys

if str(SILICO_DIR) not in sys.path:
    sys.path.insert(0, str(SILICO_DIR))

import validate_silico_inputs as vsi  # noqa: E402


def test_inputs_lock_schema_and_posix_paths() -> None:
    lock = json.loads((SILICO_DIR / "INPUTS.lock.json").read_text(encoding="utf-8"))
    assert lock["schema"] == "NMC-100M-PREREG-01/silico_inputs_lock/v2"
    assert lock["hf_dataset_repo"] == "AlephFunk/nmc-60m-silico-data-v1"
    assert lock["hf_dataset_private"] is True
    assert lock["corpus_mode"] == "packed60m"
    assert lock["corpus_summary"]["total_positions"] >= 60_000_000
    assert lock["tarball"]["bytes"] > 50_000_000
    assert len(lock["tarball"]["sha256"]) == 64

    required_keys = {
        "tokenizer.json",
        "nmc_60m_packed.npz",
        "exp1_retention_cooldown.npz",
        "babylm_blimp_ewok.json",
        "dev_panel/dev_index.json",
        "dev_panel/code_tests/shard_0000.jsonl",
        "dev_panel/educational_reference/shard_0000.jsonl",
        "dev_panel/informal_math/shard_0000.jsonl",
        "dev_panel/scientific_papers/shard_0000.jsonl",
    }
    assert set(lock["files"].keys()) == required_keys
    for rel, meta in lock["files"].items():
        assert "\\" not in rel
        assert not rel.startswith("/")
        assert meta["bytes"] > 0
        assert len(meta["sha256"]) == 64


def test_silico_scripts_unix_lf_and_no_local_paths_or_secrets() -> None:
    files_to_check = [
        SILICO_DIR / "Dockerfile",
        SILICO_DIR / "requirements.lock.txt",
        SILICO_DIR / "run_silico.sh",
        SILICO_DIR / "validate_silico_inputs.py",
        SILICO_DIR / "INPUTS.lock.json",
        SILICO_DIR / "SILICO_PROMPT.md",
        SILICO_DIR / "SILICO_PROMPT_1B_3ARM.md",
        SILICO_DIR / "SILICO_PROMPT_1B_4ARM.md",
        SILICO_DIR / "README.md",
    ]
    for fp in files_to_check:
        raw = fp.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {fp.name}; Linux Docker/bash requires LF"
        text = raw.decode("utf-8")
        assert "C:\\Users" not in text and "c:\\users" not in text.lower()
        assert "hug.txt" not in text
        assert not re.search(r"\bhf_[A-Za-z0-9]{20,}\b", text)  # No hardcoded HF tokens


def test_validator_extract_and_fail_closed_tamper_detection(tmp_path: Path) -> None:
    # Build synthetic mini tarball & matching lock to verify safe extraction + tamper rejection
    src_dir = tmp_path / "src"
    (src_dir / "dev_panel" / "code_tests").mkdir(parents=True)
    f1 = src_dir / "tokenizer.json"
    f2 = src_dir / "dev_panel" / "code_tests" / "shard_0000.jsonl"
    f1.write_text('{"model": "stub"}\n', encoding="utf-8")
    f2.write_text('{"text": "ok"}\n', encoding="utf-8")

    tar_path = tmp_path / "mini.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(f1, arcname="tokenizer.json")
        tf.add(f2, arcname="dev_panel/code_tests/shard_0000.jsonl")

    lock = {
        "schema": "NMC-100M-PREREG-01/silico_inputs_lock/v1",
        "hf_dataset_repo": "AlephFunk/nmc-10m-silico-data-v1",
        "tarball": {
            "filename": "mini.tar.gz",
            "bytes": tar_path.stat().st_size,
            "sha256": hashlib.sha256(tar_path.read_bytes()).hexdigest(),
        },
        "files": {
            "tokenizer.json": {
                "bytes": f1.stat().st_size,
                "sha256": hashlib.sha256(f1.read_bytes()).hexdigest(),
            },
            "dev_panel/code_tests/shard_0000.jsonl": {
                "bytes": f2.stat().st_size,
                "sha256": hashlib.sha256(f2.read_bytes()).hexdigest(),
            },
        },
    }
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    unpack_dir = tmp_path / "unpacked"
    receipt_path = tmp_path / "receipt.json"
    rc = vsi.main([
        "--lock", str(lock_path),
        "--data-dir", str(tmp_path / "nonexistent_ro"),
        "--unpack-dir", str(unpack_dir),
        "--tarball", str(tar_path),
        "--json-out", str(receipt_path),
    ])
    assert rc == 0
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert rec["ok"] is True
    assert rec["verified_count"] == 2

    # Tamper with unpacked file -> must fail closed with rc=1!
    (unpack_dir / "tokenizer.json").write_text('{"model": "tampered"}\n', encoding="utf-8")
    rc_bad = vsi.main([
        "--lock", str(lock_path),
        "--data-dir", str(unpack_dir),
        "--verify-only",
    ])
    assert rc_bad == 1

    # Missing inputs without auto-fetch -> must fail closed with rc=2!
    rc_miss = vsi.main([
        "--lock", str(lock_path),
        "--data-dir", str(tmp_path / "empty_dir"),
    ])
    assert rc_miss == 2

    # Unsafe tar traversal member -> rejected!
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        tf.add(f1, arcname="../escape.txt")
    with pytest.raises(ValueError, match="Unsafe tar member"):
        vsi._safe_extract_tarball(evil_tar, tmp_path / "evil_out")


def test_exact_preset_parameter_counts_and_1b_launcher_flags() -> None:
    if str(TOURN_DIR) not in sys.path:
        sys.path.insert(0, str(TOURN_DIR))
    from model_nested import SharedCoreNestedLM, get_preset

    m100 = SharedCoreNestedLM(get_preset("100m_param"), "direct")
    assert m100.unique_parameter_count() == 100_288_640

    # Verify 1b_aleph exact parameter formula without allocating 4GB weights in RAM
    p1b = get_preset("1b_aleph")
    d, m, nh, nkv, hd, v = (
        p1b.hidden_size,
        p1b.intermediate_size,
        p1b.num_attention_heads,
        p1b.num_key_value_heads,
        p1b.head_dim,
        p1b.vocab_size,
    )
    per_block = 2 * d * (nh * hd) + 2 * d * (nkv * hd) + 3 * d * m + 2 * d
    n_1b = v * d + 14 * per_block + d
    assert n_1b == 1_018_226_688

    sh_text = (SILICO_DIR / "run_silico.sh").read_text(encoding="utf-8")
    for flag in ("--preset", "--expected-params", "--lr-pretrain", "1b_aleph", "SCALE BANNER"):
        assert flag in sh_text
    p1b_md = (SILICO_DIR / "SILICO_PROMPT_1B_3ARM.md").read_text(encoding="utf-8")
    assert "1018226688" in p1b_md
    assert "flat_matched,nested_generic_aux,nested_bpd_metacoda" in p1b_md
    p1b4_md = (SILICO_DIR / "SILICO_PROMPT_1B_4ARM.md").read_text(encoding="utf-8")
    assert "1018226688" in p1b4_md
    assert "a2,flat_matched,nested_generic_aux,nested_bpd_metacoda" in p1b4_md
    assert "sft_v2_replay/run_sft_v2_replay.py" in p1b4_md
    assert "BANKED HOLD" in p1b4_md and "DO NOT LAUNCH ON SILICO" in p1b4_md

    hold = json.loads(
        (TOURN_DIR / "results_100m_param_60m_seed20261224" / "DECISION_HOLD_1B.json").read_text(encoding="utf-8")
    )
    assert hold["decision"] == "HOLD_DO_NOT_SCALE_1B"
    assert hold["silico_1b_authorized"] is False
    assert hold["sealed_split_untouched"] is True

