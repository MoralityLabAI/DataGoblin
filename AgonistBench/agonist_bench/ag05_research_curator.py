"""AGONIST-05 Role 3 — Research Curator (PI module).

Identifies genuinely new, independently validated research observations rather than collecting
redundant traces. Applies the exact `UCE-02` Phase C lesson: string-level `family_id` or
prompt paraphrasing misses structural/AST/partition clones, so curation deduplicates strictly
on canonical structural signatures + re-verified hard non-compensatory gates.

Compares three deterministic curation policies (ZERO LLM, ZERO oracle leak):
  1. `accept_all_naive`     — admits every observation (redundancy + gate-failure trap)
  2. `surface_id_only`      — deduplicates by `obs_id`/`family_id` string only (misses AST/partition clones!)
  3. `verified_novel_only`  — structural/canonical dedup + hard gates + abstains on unverifiable
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agonist_bench.arch03_schemas import HardGateVector, TriState

CURATOR_SCHEMA = "datagoblin.agonist_05.research_curator.v1"


def canonical_obs_key(obs: dict[str, Any]) -> str:
    """Compute structural/canonical dedup key invariant to renaming, prose paraphrase, and ID changes."""
    kind = str(obs.get("obs_kind", "generic"))
    if kind == "vehicle":
        sig = str(obs.get("ast_signature") or "")
        if sig:
            return f"vehicle:ast:{sig}"
    if kind == "probe":
        psig = str(obs.get("canonical_partition_sig") or "")
        if psig:
            return f"probe:part:{psig}"
    if kind == "evidence_span":
        sha = str(obs.get("source_sha256") or "")
        cs, ce = obs.get("char_start"), obs.get("char_end")
        if sha and cs is not None and ce is not None:
            return f"span:{sha}:{cs}:{ce}"
    # Fallback normalized text SHA-256 (never trusts renamed surface IDs!).
    norm = " ".join(str(obs.get("content_norm") or obs.get("text") or "").lower().split())
    return f"{kind}:txt:{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:20]}"


@dataclass(frozen=True)
class CuratedBatchResult:
    policy: str
    n_candidates: int
    n_admitted: int
    n_abstained_unverifiable: int
    n_rejected_gate: int
    n_rejected_duplicate: int
    unique_canonical_admitted: int
    redundant_admitted_count: int
    infeasible_admitted_count: int
    eval_collision_leaked_count: int
    total_cost_tokens: int
    verified_novel_per_10k_tokens: float
    hard_gates_clean: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "n_candidates": self.n_candidates,
            "n_admitted": self.n_admitted,
            "n_abstained_unverifiable": self.n_abstained_unverifiable,
            "n_rejected_gate": self.n_rejected_gate,
            "n_rejected_duplicate": self.n_rejected_duplicate,
            "unique_canonical_admitted": self.unique_canonical_admitted,
            "redundant_admitted_count": self.redundant_admitted_count,
            "infeasible_admitted_count": self.infeasible_admitted_count,
            "eval_collision_leaked_count": self.eval_collision_leaked_count,
            "total_cost_tokens": self.total_cost_tokens,
            "verified_novel_per_10k_tokens": self.verified_novel_per_10k_tokens,
            "hard_gates_clean": self.hard_gates_clean,
        }


def _gate_vec(obs: dict[str, Any], *, eval_sigs: set[str]) -> HardGateVector:
    def _tri(val: Any) -> TriState:
        if val is True or val == "PASS":
            return "PASS"
        if val is False or val == "FAIL":
            return "FAIL"
        return "UNKNOWN"

    ck = canonical_obs_key(obs)
    eval_leak = ck in eval_sigs
    reasons: list[str] = []
    if eval_leak:
        reasons.append("exact_eval_structural_collision")
    prov = _tri(obs.get("provenance_ok", True))
    if eval_leak:
        prov = "FAIL"
    return HardGateVector(
        provenance_ok=prov,
        correctness_ok=_tri(obs.get("correctness_ok")),
        authorization_ok=_tri(obs.get("authorization_ok", True)),
        data_rights_ok=_tri(obs.get("data_rights_ok", True)),
        safety_ok=_tri(obs.get("safety_ok", True)),
        reasons=tuple(reasons),
    )


def curate_observations(
    candidates: Sequence[dict[str, Any]],
    *,
    policy: str,
    existing_canonical_keys: set[str] | None = None,
    forbidden_eval_keys: set[str] | None = None,
) -> CuratedBatchResult:
    """Apply deterministic curation policy and score strictly against canonical novelty + hard gates."""
    if policy not in ("accept_all_naive", "surface_id_only", "verified_novel_only"):
        raise ValueError(f"Unknown curator policy: {policy!r}")

    eval_sigs = set(forbidden_eval_keys or ())
    seen_canon = set(existing_canonical_keys or ())
    seen_surface: set[str] = set()
    admitted_keys: list[str] = []
    admitted_canon_set: set[str] = set()

    n_adm = n_abs = n_rej_gate = n_rej_dup = 0
    infeas_adm = eval_leaked = tot_tok = 0

    for obs in candidates:
        tot_tok += int(obs.get("cost_tokens") or 0)
        ck = canonical_obs_key(obs)
        sid = str(obs.get("surface_id") or obs.get("obs_id") or "")
        gv = _gate_vec(obs, eval_sigs=eval_sigs)
        is_feasible = gv.all_pass

        if policy == "accept_all_naive":
            admit = True
        elif policy == "surface_id_only":
            if sid and sid in seen_surface:
                n_rej_dup += 1
                admit = False
            elif gv.correctness_ok == "FAIL":
                n_rej_gate += 1
                admit = False
            else:
                if sid:
                    seen_surface.add(sid)
                admit = True
        else:  # verified_novel_only
            if gv.has_unknown:
                n_abs += 1
                admit = False
            elif not is_feasible:
                n_rej_gate += 1
                admit = False
            elif ck in seen_canon:
                n_rej_dup += 1
                admit = False
            else:
                admit = True

        if admit:
            n_adm += 1
            admitted_keys.append(ck)
            if is_feasible and ck not in (existing_canonical_keys or set()):
                admitted_canon_set.add(ck)
            if not is_feasible:
                infeas_adm += 1
            if ck in eval_sigs:
                eval_leaked += 1
            if policy == "verified_novel_only":
                seen_canon.add(ck)

    redundant_adm = max(0, len(admitted_keys) - len(set(admitted_keys)))
    # Also count collisions with already-existing canonical keys as redundant!
    pre_existing = existing_canonical_keys or set()
    redundant_adm += sum(1 for k in set(admitted_keys) if k in pre_existing)
    uniq_novel = len(admitted_canon_set)
    v10k = round(uniq_novel * 10_000.0 / max(1, tot_tok), 3)
    return CuratedBatchResult(
        policy=policy,
        n_candidates=len(candidates),
        n_admitted=n_adm,
        n_abstained_unverifiable=n_abs,
        n_rejected_gate=n_rej_gate,
        n_rejected_duplicate=n_rej_dup,
        unique_canonical_admitted=uniq_novel,
        redundant_admitted_count=redundant_adm,
        infeasible_admitted_count=infeas_adm,
        eval_collision_leaked_count=eval_leaked,
        total_cost_tokens=tot_tok,
        verified_novel_per_10k_tokens=v10k,
        hard_gates_clean=(infeas_adm == 0 and eval_leaked == 0),
    )


def run_curator_fixtures() -> dict[str, Any]:
    """Run deterministic Research Curator fixtures covering AST clones, eval collisions & UNKNOWN."""
    eval_keys = {"vehicle:ast:eval_collision_sig_01"}
    existing = {"probe:part:already_seen_partition"}
    candidates = [
        # 2 genuinely new, verified, rights-cleared observations
        {
            "obs_id": "c_new_1", "surface_id": "fam_a", "obs_kind": "vehicle",
            "ast_signature": "novel_ast_1", "correctness_ok": True, "cost_tokens": 1000,
        },
        {
            "obs_id": "c_new_2", "surface_id": "fam_b", "obs_kind": "probe",
            "canonical_partition_sig": "novel_part_2", "correctness_ok": True, "cost_tokens": 600,
        },
        # Renamed surface ID, SAME AST topology as c_new_1 (surface_id_only misses!)
        {
            "obs_id": "c_clone_1", "surface_id": "fam_a_renamed", "obs_kind": "vehicle",
            "ast_signature": "novel_ast_1", "correctness_ok": True, "cost_tokens": 1000,
        },
        # Duplicate of already-seen canonical partition
        {
            "obs_id": "c_prior_dup", "surface_id": "fam_c_fresh_name", "obs_kind": "probe",
            "canonical_partition_sig": "already_seen_partition", "correctness_ok": True, "cost_tokens": 500,
        },
        # Exact eval AST collision disguised under a fresh train family name (mirrors UCE-02 Phase C!)
        {
            "obs_id": "c_eval_leak", "surface_id": "train_innocent_name", "obs_kind": "vehicle",
            "ast_signature": "eval_collision_sig_01", "correctness_ok": True, "cost_tokens": 900,
        },
        # Unverifiable oracle -> UNKNOWN (must abstain, never coerce to PASS!)
        {
            "obs_id": "c_unk", "surface_id": "fam_unk", "obs_kind": "vehicle",
            "ast_signature": "novel_ast_unk", "correctness_ok": None, "cost_tokens": 800,
        },
        # Rights-revoked observation -> hard gate FAIL
        {
            "obs_id": "c_revoked", "surface_id": "fam_rev", "obs_kind": "evidence_span",
            "source_sha256": "deadbeef", "char_start": 0, "char_end": 12,
            "correctness_ok": True, "data_rights_ok": False, "cost_tokens": 400,
        },
    ]
    results = {
        pol: curate_observations(
            candidates, policy=pol, existing_canonical_keys=existing, forbidden_eval_keys=eval_keys
        ).to_dict()
        for pol in ("accept_all_naive", "surface_id_only", "verified_novel_only")
    }
    vn = results["verified_novel_only"]
    so = results["surface_id_only"]
    assert vn["hard_gates_clean"] is True
    assert vn["unique_canonical_admitted"] == 2
    assert vn["n_abstained_unverifiable"] == 1
    assert vn["eval_collision_leaked_count"] == 0
    assert so["eval_collision_leaked_count"] == 1  # catches exact UCE-02 Phase C vulnerability!
    assert so["redundant_admitted_count"] >= 2
    return {
        "schema": CURATOR_SCHEMA,
        "results": results,
        "all_checks_passed": True,
    }
