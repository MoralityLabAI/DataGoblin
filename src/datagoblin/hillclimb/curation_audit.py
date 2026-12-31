"""Offline CompactRSI and cleanroom Lean formal-proof custody auditor.

Complements ``datagoblin.hillclimb.curate`` (mechanical split custody, deduplication, and
per-root caps) with deterministic, CPU-only screening for:

1. CompactRSI periodic-learning batches (anti-saturation, relational feature preservation,
   conditioning-tax separation, separatrix curvature radius guard, 3-locus consortium routing,
   Regime-3 hybrid sleep-phase invariant mining, and monotone atlas expansion).
2. Cleanroom Lean 4 formal-proof custody (fresh-kernel vs historical-receipt provenance,
   SHA-256 source pinning, autoImplicit=false, standard axiom allowlist vs compiler-trust
   separation, constructive vacuity disproofs + concrete nonvacuity witnesses, bound-fidelity
   checks, statement mutation controls, joint-import regression, and Proof Rosetta links).
3. Goose GDK skill-tree integrity (frontmatter, 96 KiB cap, LF line endings, load_skill link
   integrity, and local-path / token hygiene).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from .curate import ROOT_KEYS, TRAIN_SPLITS, canonical, sha256_file

SCHEMA = "datagoblin.hillclimb.curation_audit.v1"
MAX_SKILL_FILE_BYTES = 96 * 1024

STANDARD_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
COMPILER_TRUST_AXIOMS = frozenset({"Lean.ofReduceBool", "Lean.trustCompiler", "native_decide"})
FORBIDDEN_LEAN_AXIOMS = frozenset({"sorryAx", "admit"})
VALID_PROVENANCES = frozenset({"fresh_kernel", "historical_receipt"})
VALID_CONSORTIUM_CERTS = frozenset({"cavity_box_saw", "exact_algebraic", "exact_env", "abstain_routed"})
VALID_SLEEP_REGIMES = frozenset({"regime3_hybrid_svd_exact"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LOAD_SKILL_RE = re.compile(r'load_skill\(name:\s*"([^"]+)"\)')
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_user_path", re.compile(r"(?i)[A-Z]:\\Users\\")),
    ("worktree_drive_path", re.compile(r"(?i)[A-Z]:\\chs-worktrees")),
    ("gdrive_mount_path", re.compile(r"(?i)[A-Z]:\\My Drive")),
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _first_str(row: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{number}: expected a JSON object")
        rows.append(row)
    return rows


def _audit_compact_rsi(
    block: Mapping[str, Any],
    *,
    max_random_legal_rate: float,
    rejected: set[str],
    quarantined: set[str],
) -> None:
    rate = block.get("random_legal_rate")
    if rate is not None:
        if not _is_number(rate) or not (0.0 <= float(rate) <= 1.0):
            rejected.add("invalid_random_legal_rate")
        elif float(rate) > max_random_legal_rate:
            quarantined.add("saturated_curriculum")

    if block.get("has_relational_features") is False:
        quarantined.add("missing_relational_features")

    info_delta = block.get("info_bits_delta")
    cond_delta = block.get("cond_tax_bits_delta")
    wq50_delta = block.get("wq50_delta")
    tax_rose = (_is_number(cond_delta) and float(cond_delta) > 0.0) or (
        _is_number(wq50_delta) and float(wq50_delta) > 0.0
    )
    info_gained = _is_number(info_delta) and float(info_delta) > 0.0
    if tax_rose and not info_gained:
        quarantined.add("conditioning_tax_without_info_gain")

    if block.get("det_negative") is True:
        quarantined.add("det_negative_quantization_cliff")

    jet_order = block.get("jet_order")
    norm_y = block.get("norm_y")
    r_curv = block.get("r_curv")
    if _is_int(jet_order) and int(jet_order) >= 2 and (
        not (_is_number(norm_y) and _is_number(r_curv)) or float(norm_y) >= float(r_curv)
    ):
        rejected.add("separatrix_foldback_risk")

    if block.get("saddle_node_ghost") is True:
        quarantined.add("saddle_node_ghost_escalation")

    consortium = block.get("consortium_loci")
    if isinstance(consortium, Mapping):
        cert = consortium.get("certification")
        if cert == "local_contraction_only":
            rejected.add("local_contraction_unproven_global")
        elif cert is not None and cert not in VALID_CONSORTIUM_CERTS:
            rejected.add("invalid_consortium_certification")
        in_exceptional = any(consortium.get(key) is True for key in ("z_spec", "z_readout", "z_bethe"))
        if in_exceptional and cert != "abstain_routed":
            quarantined.add("consortium_exceptional_locus")

    mining = block.get("sleep_mining")
    if isinstance(mining, Mapping):
        regime = mining.get("regime")
        exact_cert = mining.get("exact_post_cert")
        false_pos = mining.get("false_positives")
        if (
            regime not in VALID_SLEEP_REGIMES
            or exact_cert is not True
            or not _is_int(false_pos)
            or int(false_pos) != 0
        ):
            rejected.add("unverified_sleep_mining")


def _audit_lean(
    block: Mapping[str, Any],
    *,
    rejected: set[str],
    quarantined: set[str],
) -> None:
    provenance = block.get("provenance")
    if provenance == "historical_receipt":
        quarantined.add("historical_receipt_only")
    elif provenance != "fresh_kernel":
        rejected.add("invalid_lean_provenance")

    source_sha = block.get("source_sha256")
    if not isinstance(source_sha, str) or not _SHA256_RE.match(source_sha):
        rejected.add("invalid_source_sha256")

    if block.get("auto_implicit") is not False:
        rejected.add("auto_implicit_enabled")

    axioms_raw = block.get("axioms")
    if not isinstance(axioms_raw, list) or not all(isinstance(item, str) for item in axioms_raw):
        rejected.add("sorry_or_unregistered_axiom")
    else:
        axiom_set = set(axioms_raw)
        if axiom_set & FORBIDDEN_LEAN_AXIOMS:
            rejected.add("sorry_or_unregistered_axiom")
        unknown = axiom_set - STANDARD_LEAN_AXIOMS - COMPILER_TRUST_AXIOMS - FORBIDDEN_LEAN_AXIOMS
        if unknown:
            rejected.add("sorry_or_unregistered_axiom")
        if axiom_set & COMPILER_TRUST_AXIOMS:
            quarantined.add("compiler_trust_required")

    if block.get("vacuity_conflict_detected") is True:
        rejected.add("vacuity_conflict")

    if block.get("conditional") is True:
        if block.get("nonvacuity_witness_checked") is not True:
            rejected.add("missing_nonvacuity_witness")
        if block.get("unconditional_prose_claim") is True:
            rejected.add("conditional_claimed_unconditional")

    if block.get("lean_proves_weaker_bound") is True:
        rejected.add("weaker_bound_mismatch")

    mut_passed = block.get("mutation_controls_passed")
    mut_total = block.get("mutation_controls_total")
    if not (_is_int(mut_passed) and _is_int(mut_total) and int(mut_total) >= 1 and int(mut_passed) == int(mut_total)):
        rejected.add("mutation_controls_failed")

    if block.get("joint_import_ok") is not True:
        rejected.add("joint_import_failed")

    links = block.get("rosetta_declaration_links")
    if not isinstance(links, list) or not links or not all(isinstance(x, str) and x.strip() for x in links):
        rejected.add("missing_rosetta_links")


def audit_row(row: Mapping[str, Any], *, max_random_legal_rate: float = 0.50) -> dict[str, Any]:
    """Audit one candidate JSONL row and return its deterministic disposition and reasons."""
    rejected: set[str] = set()
    quarantined: set[str] = set()

    root = _first_str(row, ROOT_KEYS)
    split = row.get("split")
    if root is None or not isinstance(split, str):
        rejected.add("missing_custody_fields")
    elif split not in TRAIN_SPLITS:
        rejected.add("non_train_split")

    compact_rsi = row.get("compact_rsi")
    if compact_rsi is not None:
        if not isinstance(compact_rsi, Mapping):
            rejected.add("invalid_compact_rsi_block")
        else:
            _audit_compact_rsi(
                compact_rsi,
                max_random_legal_rate=max_random_legal_rate,
                rejected=rejected,
                quarantined=quarantined,
            )

    lean_audit = row.get("lean_audit")
    if lean_audit is not None:
        if not isinstance(lean_audit, Mapping):
            rejected.add("invalid_lean_audit_block")
        else:
            _audit_lean(lean_audit, rejected=rejected, quarantined=quarantined)

    if rejected:
        disposition = "rejected"
    elif quarantined:
        disposition = "quarantined"
    else:
        disposition = "admitted"
    reasons = sorted(rejected | quarantined)
    return {
        "root": root,
        "split": split,
        "disposition": disposition,
        "reasons": reasons,
        "rejected_reasons": sorted(rejected),
        "quarantined_reasons": sorted(quarantined),
    }


def audit_inputs(
    inputs: Sequence[Path],
    out: Path,
    *,
    max_random_legal_rate: float = 0.50,
) -> dict[str, Any]:
    """Audit candidate JSONL files and write partitioned outputs plus a SHA-256 report."""
    if not inputs:
        raise ValueError("at least one input JSONL file is required")
    if not (0.0 <= max_random_legal_rate <= 1.0):
        raise ValueError("max_random_legal_rate must be between 0.0 and 1.0")

    loaded = [(path, _read_jsonl(path)) for path in inputs]
    admitted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for path, rows in loaded:
        for line, row in enumerate(rows, start=1):
            verdict = audit_row(row, max_random_legal_rate=max_random_legal_rate)
            for reason in verdict["reasons"]:
                reason_counts[reason] += 1
            digest = hashlib.sha256(canonical(row).encode("utf-8")).hexdigest()
            envelope = {
                "input": path.name,
                "line": line,
                "digest": digest,
                "disposition": verdict["disposition"],
                "reasons": verdict["reasons"],
            }
            if verdict["disposition"] == "admitted":
                admitted.append({**row, "training_ready": False, "curation_audit": envelope})
            elif verdict["disposition"] == "quarantined":
                quarantined.append({**row, "training_ready": False, "curation_audit": envelope})
            else:
                rejected.append({"root": verdict["root"], "split": verdict["split"], **envelope})

    out.mkdir(parents=True, exist_ok=True)
    for name, bucket in (
        ("admitted.jsonl", admitted),
        ("quarantined.jsonl", quarantined),
        ("rejected.jsonl", rejected),
    ):
        with (out / name).open("w", encoding="utf-8", newline="\n") as stream:
            for item in bucket:
                stream.write(canonical(item) + "\n")

    report = {
        "schema": SCHEMA,
        "max_random_legal_rate": max_random_legal_rate,
        "inputs": [{"name": path.name, "sha256": sha256_file(path), "rows": len(rows)} for path, rows in loaded],
        "counts": {
            "admitted": len(admitted),
            "quarantined": len(quarantined),
            "rejected": len(rejected),
        },
        "reasons": dict(sorted(reason_counts.items())),
        "training_ready": False,
        "outputs": {
            name: sha256_file(out / name) for name in ("admitted.jsonl", "quarantined.jsonl", "rejected.jsonl")
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def audit_atlas_history(snapshots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify periodic CompactRSI atlas snapshots satisfy Z_{k+1} >= Z_k and B_{k+1} >= B_k."""
    if not snapshots:
        return {"ok": False, "violations": [{"index": 0, "reason": "empty_atlas_history"}], "snapshots": 0}
    violations: list[dict[str, Any]] = []
    prev_z: set[str] | None = None
    prev_b: float | None = None
    for index, snap in enumerate(snapshots):
        loci_raw = snap.get("loci")
        bound = snap.get("bound")
        if not isinstance(loci_raw, list) or not all(isinstance(x, str) and x for x in loci_raw):
            violations.append({"index": index, "reason": "invalid_loci_list"})
            continue
        if not _is_number(bound):
            violations.append({"index": index, "reason": "invalid_bound"})
            continue
        curr_z = set(loci_raw)
        curr_b = float(bound)
        if prev_z is not None:
            dropped = sorted(prev_z - curr_z)
            if dropped:
                violations.append({"index": index, "reason": "loci_regression", "dropped": dropped})
        if prev_b is not None and curr_b < prev_b:
            violations.append({"index": index, "reason": "bound_regression", "prev": prev_b, "curr": curr_b})
        prev_z = curr_z
        prev_b = curr_b
    return {"ok": not violations, "violations": violations, "snapshots": len(snapshots)}


def _parse_frontmatter(text: str) -> dict[str, str] | None:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end = idx
            break
    if end is None:
        return None
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line and not line.startswith(" "):
            key, _, val = line.partition(":")
            fields[key.strip()] = val.strip()
    return fields


def audit_skills_dir(skills_dir: Path) -> dict[str, Any]:
    """Validate every Goose GDK skill under ``skills_dir`` against GDK loading and hygiene rules."""
    if not skills_dir.is_dir():
        return {"ok": False, "skills": [], "errors": [f"skills directory not found: {skills_dir.name}"]}

    errors: list[str] = []
    discovered: dict[str, set[str]] = {}
    file_count = 0

    for child in sorted(skills_dir.iterdir()):
        if not child.is_dir():
            continue
        skill_md = child / "SKILL.md"
        if not skill_md.is_file():
            errors.append(f"{child.name}: missing SKILL.md")
            continue
        raw_bytes = skill_md.read_bytes()
        if b"\r\n" in raw_bytes:
            errors.append(f"{child.name}/SKILL.md: CRLF line endings")
        text = raw_bytes.decode("utf-8")
        fm = _parse_frontmatter(text)
        if fm is None:
            errors.append(f"{child.name}/SKILL.md: missing YAML frontmatter")
            continue
        name = fm.get("name", "")
        desc = fm.get("description", "")
        if name != child.name:
            errors.append(f"{child.name}/SKILL.md: frontmatter name {name!r} != directory name {child.name!r}")
        if not desc:
            errors.append(f"{child.name}/SKILL.md: empty frontmatter description")
        rel_files: set[str] = set()
        for path in sorted(child.rglob("*")):
            if not path.is_file():
                continue
            file_count += 1
            rel = path.relative_to(child).as_posix()
            rel_files.add(rel)
            data = path.read_bytes()
            if len(data) > MAX_SKILL_FILE_BYTES:
                errors.append(f"{child.name}/{rel}: {len(data)} bytes exceeds {MAX_SKILL_FILE_BYTES} byte cap")
            if b"\r\n" in data:
                errors.append(f"{child.name}/{rel}: CRLF line endings")
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                errors.append(f"{child.name}/{rel}: non-UTF-8 content")
                continue
            for label, pattern in _LEAK_PATTERNS:
                if pattern.search(content):
                    errors.append(f"{child.name}/{rel}: leaked {label}")
        discovered[child.name] = rel_files

    if not discovered:
        errors.append("no skills discovered")

    # Cross-check all literal load_skill(name: "...") references across discovered skills.
    for skill_name, rel_files in discovered.items():
        skill_root = skills_dir / skill_name
        for rel in sorted(rel_files):
            content = (skill_root / rel).read_text(encoding="utf-8")
            for target in _LOAD_SKILL_RE.findall(content):
                if "<" in target or ">" in target:
                    continue
                if "/" not in target:
                    if target not in discovered:
                        errors.append(f"{skill_name}/{rel}: broken load_skill target {target!r}")
                else:
                    ref_skill, _, ref_rel = target.partition("/")
                    if ref_skill not in discovered or ref_rel not in discovered[ref_skill]:
                        errors.append(f"{skill_name}/{rel}: broken load_skill target {target!r}")

    return {
        "ok": not errors,
        "skills": sorted(discovered),
        "files_checked": file_count,
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit DataGoblin CompactRSI & Lean formal-proof curation inputs.")
    parser.add_argument("--inputs", type=Path, nargs="+", help="Candidate JSONL files to audit.")
    parser.add_argument("--out", type=Path, help="Output directory for report.json and partitioned JSONL files.")
    parser.add_argument(
        "--max-random-legal-rate",
        type=float,
        default=0.50,
        help="Saturation threshold for compact_rsi.random_legal_rate (default: 0.50).",
    )
    parser.add_argument("--atlas-history", type=Path, help="JSONL file of periodic CompactRSI atlas snapshots.")
    parser.add_argument("--check-skills", type=Path, help="Validate a Goose GDK skills directory.")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if any row is quarantined or rejected.")
    args = parser.parse_args(argv)

    if not args.inputs and not args.atlas_history and not args.check_skills:
        parser.error("provide at least one of --inputs, --atlas-history, or --check-skills")

    summary: dict[str, Any] = {}
    exit_code = 0

    if args.check_skills is not None:
        skills_report = audit_skills_dir(args.check_skills)
        summary["skills"] = skills_report
        if not skills_report["ok"]:
            exit_code = 2

    if args.atlas_history is not None:
        snapshots = _read_jsonl(args.atlas_history)
        atlas_report = audit_atlas_history(snapshots)
        summary["atlas"] = atlas_report
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "atlas_report.json").write_text(
                json.dumps(atlas_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if not atlas_report["ok"]:
            exit_code = 2

    if args.inputs is not None:
        if args.out is None:
            parser.error("--out is required with --inputs")
        report = audit_inputs(args.inputs, args.out, max_random_legal_rate=args.max_random_legal_rate)
        summary["curation_audit"] = {
            "counts": report["counts"],
            "reasons": report["reasons"],
        }
        if args.strict and (report["counts"]["rejected"] > 0 or report["counts"]["quarantined"] > 0):
            exit_code = 2

    print(json.dumps(summary, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
