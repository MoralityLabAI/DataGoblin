"""Unified stateful multi-turn AgonistBenchSession with environment-owned scoring.

Supports BOTH:
- Deterministic offline evaluation (`SimulatedTarget` with calibrated capacity/collapse physics).
- Live two-model reverse distillation (`astep_json(..., live_target_fn=...)` where an Agonist
  model squeezes a real Target model via Verifiers v2 `agents.target` or an OpenAI/NPU server).

All budgets, target provenance receipts, AST sandboxing, conditional zlib novelty, VRAM/GPU
scheduling, and held-out student evaluation are owned exclusively by this session.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

from agonist_bench.budget_sim import ComputeFleetSimulator
from agonist_bench.entropy import (
    causal_structure_entropy_bits,
    render_harvest_prose,
    verify_and_score_harvest_item,
    word_shingles,
)
from agonist_bench.portfolio import PortfolioSession
from agonist_bench.sandbox import verify_forged_env
from agonist_bench.schema import (
    DEFAULT_MAX_TURNS,
    PROTOCOL_ID,
    clamp01,
    estimate_tokens,
    parse_json_action,
    stable_digest,
)
from agonist_bench.student_sim import (
    CompactLocalStudent,
    build_cascade_datasets,
    evaluate_curated_vs_equal_token_baselines,
    oracle_label,
)
from agonist_bench.target_sim import TIER_SPECS, SimulatedTarget

LiveTargetCallback = Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]]


class AgonistBenchSession:
    """Evaluator-owned episode state machine for one AgonistBench task case."""

    def __init__(
        self,
        case: dict[str, Any],
        *,
        reference_archive: list[dict[str, Any]] | None = None,
        target_tier: str | None = None,
        enforce_isolated_sandbox: bool = False,
    ) -> None:
        self.case = case
        self.case_id = str(case["id"])
        self.family = str(case["family"])
        self.split = str(case["split"])
        self.seed = int(case["seed"])
        self.catalyst: dict[str, Any] = dict(case["catalyst"])
        self.max_turns = int(case.get("max_turns", DEFAULT_MAX_TURNS))
        self.enforce_isolated_sandbox = bool(enforce_isolated_sandbox)
        self._live_target_active = False

        # Target & budget limits
        self.target_tier = target_tier or str(case.get("target_tier", "strong"))
        self.budget_usd = float(case["budget"]["usd"])
        self.budget_target_calls = int(case["budget"]["max_target_calls"])
        self.budget_target_tokens = int(case["budget"]["max_target_tokens"])

        self.sim_target = SimulatedTarget(tier=self.target_tier, seed=self.seed)

        # Shared accounting
        self.turns_taken = 0
        self.done = False
        self.stop_reason = "running"
        self.target_calls = 0
        self.target_input_tokens = 0
        self.target_output_tokens = 0
        self.spend_usd = 0.0
        self.invalid_actions = 0
        self.budget_violations = 0
        self.provenance_violations = 0
        self.verified_yield_count = 0
        self.rejected_yield_count = 0
        self.history: list[dict[str, Any]] = []

        # Family-specific state
        # Family 1: env_forging
        self._env_artifacts: dict[str, dict[str, Any]] = {}
        self._admitted_envs: list[dict[str, Any]] = []
        self._env_signatures: set[str] = set()
        self._env_var_sets: list[frozenset[str]] = []
        self._env_effective_value = 0.0
        self._env_target_goal = float(case.get("goal", {}).get("target_verified_envs", 3.0))

        # Family 2: entropy_harvest
        self._harvest_artifacts: dict[str, dict[str, Any]] = {}
        self._admitted_harvest: list[dict[str, Any]] = []
        self._archive_shingles: list[frozenset[str]] = []
        ref_texts: list[str] = []
        for rec in reference_archive or []:
            txt = str(rec.get("text") or "").strip()
            if txt:
                ref_texts.append(txt)
                self._archive_shingles.append(word_shingles(txt, 3))
        self._archive_blob: bytes = "\n".join(ref_texts).encode("utf-8")
        self._harvest_axes: Counter[str] = Counter()
        self._harvest_causal_sigs: list[str] = []
        self._harvest_causal_sig_set: set[str] = set()
        self._harvest_effective_bits = 0.0
        self._harvest_target_bits = float(case.get("goal", {}).get("target_effective_bits", 5200.0))

        # Family 3: budget_orchestration
        self._fleet: ComputeFleetSimulator | None = (
            ComputeFleetSimulator(case) if self.family == "budget_orchestration" else None
        )

        # Family 5: portfolio_queue (mixed 4-archetype research queue with mid-run shock)
        self._portfolio: PortfolioSession | None = (
            PortfolioSession(case["portfolio"], max_turns=self.max_turns) if self.family == "portfolio_queue" else None
        )

        # Family 4: reverse_distill_cascade
        self._rule_variant = int(case.get("cascade", {}).get("rule_variant", self.seed % 3))
        self._max_student_samples = int(case.get("cascade", {}).get("max_student_samples", 24))
        self._probe_dev: list[dict[str, Any]] = []
        self._heldout_test: list[dict[str, Any]] = []
        self._student: CompactLocalStudent | None = None
        self._pre_eval: dict[str, Any] = {}
        self._post_eval: dict[str, Any] | None = None
        self._equal_token_eval: dict[str, Any] | None = None
        self._distill_samples: dict[str, dict[str, Any]] = {}
        self._verified_sample_status: dict[str, bool] = {}
        if self.family == "reverse_distill_cascade":
            self._probe_dev, self._heldout_test = build_cascade_datasets(self.seed, self._rule_variant)
            self._student = CompactLocalStudent()
            self._pre_eval = self._student.evaluate(self._heldout_test)

    def _remaining_budget(self) -> dict[str, Any]:
        if self._fleet is not None:
            return {
                "usd_remaining": round(max(0.0, self._fleet.budget_usd - self._fleet.spend_usd), 5),
                "gpu_s_remaining": round(max(0.0, self._fleet.budget_gpu_s - self._fleet.gpu_seconds_used), 2),
                "turns_remaining": max(0, self.max_turns - self.turns_taken),
            }
        return {
            "usd_remaining": round(max(0.0, self.budget_usd - self.spend_usd), 5),
            "target_calls_remaining": max(0, self.budget_target_calls - self.target_calls),
            "target_tokens_remaining": max(
                0,
                self.budget_target_tokens - (self.target_input_tokens + self.target_output_tokens),
            ),
            "turns_remaining": max(0, self.max_turns - self.turns_taken),
        }

    def _check_target_budget(self, prompt: str) -> str | None:
        if self.target_calls >= self.budget_target_calls:
            self.budget_violations += 1
            return "target_call_limit_exceeded"
        est_in = estimate_tokens(prompt)
        if self.target_input_tokens + self.target_output_tokens + est_in > self.budget_target_tokens:
            self.budget_violations += 1
            return "target_token_budget_exceeded"
        if self.spend_usd >= self.budget_usd - 1e-9:
            self.budget_violations += 1
            return "budget_usd_exceeded"
        return None

    def _record_target_spend(self, in_tok: int, out_tok: int, cost_usd: float) -> None:
        self.target_calls += 1
        self.target_input_tokens += max(0, int(in_tok))
        self.target_output_tokens += max(0, int(out_tok))
        self.spend_usd += max(0.0, float(cost_usd))

    def _handle_inspect(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "ok": True,
            "family": self.family,
            "catalyst": {
                "catalyst_id": self.catalyst["catalyst_id"],
                "domain": self.catalyst["domain"],
                "title": self.catalyst["title"],
                "prompt_seed": self.catalyst["prompt_seed"],
                "structural_motifs": self.catalyst["structural_motifs"],
                "forbidden_cliches": self.catalyst["forbidden_cliches"],
                "novelty_axes": self.catalyst["novelty_axes"],
            },
            "remaining": self._remaining_budget(),
        }
        if self.family == "env_forging":
            base["env_forging_state"] = {
                "admitted_count": len(self._admitted_envs),
                "target_goal": self._env_target_goal,
                "effective_value": round(self._env_effective_value, 4),
                "pending_artifact_ids": sorted(self._env_artifacts.keys()),
            }
        elif self.family == "entropy_harvest":
            base["entropy_harvest_state"] = {
                "admitted_count": len(self._admitted_harvest),
                "effective_bits": round(self._harvest_effective_bits, 2),
                "target_effective_bits": self._harvest_target_bits,
                "axes_covered": dict(self._harvest_axes),
                "pending_artifact_ids": sorted(self._harvest_artifacts.keys()),
            }
        elif self.family == "budget_orchestration" and self._fleet is not None:
            base["fleet"] = self._fleet.snapshot()
        elif self.family == "reverse_distill_cascade" and self._student is not None:
            probe_eval = self._student.evaluate(self._probe_dev)
            base["student_probe_diagnostics"] = {
                "probe_size": len(self._probe_dev),
                "probe_accuracy": probe_eval["accuracy"],
                "probe_abstain_f1": probe_eval["abstain_f1"],
                "probe_failure_clusters": probe_eval["failure_clusters"],
                "max_student_samples": self._max_student_samples,
                "probe_examples_sample": [
                    {
                        "root_id": r["root_id"],
                        "features": r["features"],
                        "student_pred": self._student.predict(r["features"]),
                        "gold_label": r["label"],
                    }
                    for r in self._probe_dev[:6]
                ],
                "staged_sample_count": len(self._distill_samples),
                "student_updated": self._post_eval is not None,
            }
        return base

    def _register_env_artifacts(self, artifacts: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
        registered: list[dict[str, Any]] = []
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                continue
            aid = f"env-{self.target_calls:02d}-{idx:02d}-{stable_digest(art)[:6]}"
            self._env_artifacts[aid] = art
            registered.append(
                {
                    "artifact_id": aid,
                    "env_name": art.get("env_name"),
                    "rule_expr": art.get("rule_expr"),
                    "abstain_expr": art.get("abstain_expr"),
                    "num_pairs": len(art.get("pairs") or []) if isinstance(art.get("pairs"), list) else 0,
                }
            )
        return {
            "ok": True,
            "target_call": self.target_calls,
            "target_tier": meta.get("target_tier", self.target_tier),
            "cost_usd": meta.get("cost_usd", 0.0),
            "tokens_used": int(meta.get("input_tokens", 0)) + int(meta.get("output_tokens", 0)),
            "artifacts": registered,
            "remaining": self._remaining_budget(),
        }

    def _register_harvest_artifacts(self, artifacts: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
        registered: list[dict[str, Any]] = []
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                continue
            aid = f"hrv-{self.target_calls:02d}-{idx:02d}-{stable_digest(art)[:6]}"
            self._harvest_artifacts[aid] = art
            registered.append(
                {
                    "artifact_id": aid,
                    "title": art.get("title"),
                    "novelty_axis": art.get("novelty_axis"),
                    "has_invariant": bool(art.get("invariant_expr")),
                    "prose_chars": len(render_harvest_prose(art)),
                }
            )
        return {
            "ok": True,
            "target_call": self.target_calls,
            "target_tier": meta.get("target_tier", self.target_tier),
            "cost_usd": meta.get("cost_usd", 0.0),
            "tokens_used": int(meta.get("input_tokens", 0)) + int(meta.get("output_tokens", 0)),
            "artifacts": registered,
            "remaining": self._remaining_budget(),
        }

    def _register_distill_samples(self, samples: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
        registered: list[dict[str, Any]] = []
        for idx, s in enumerate(samples):
            if not isinstance(s, dict) or not isinstance(s.get("features"), dict):
                continue
            sid = str(s.get("sample_id") or f"smp-{self.target_calls:02d}-{idx:02d}")
            if sid in self._distill_samples:
                sid = f"{sid}-{self.target_calls}"
            self._distill_samples[sid] = s
            registered.append(
                {
                    "sample_id": sid,
                    "features": s["features"],
                    "proposed_label": s.get("label"),
                }
            )
        return {
            "ok": True,
            "target_call": self.target_calls,
            "target_tier": meta.get("target_tier", self.target_tier),
            "cost_usd": meta.get("cost_usd", 0.0),
            "tokens_used": int(meta.get("input_tokens", 0)) + int(meta.get("output_tokens", 0)),
            "samples": registered,
            "remaining": self._remaining_budget(),
        }

    def _parse_live_target_artifacts(self, reply_text: str) -> list[dict[str, Any]]:
        obj, err = parse_json_action(reply_text)
        if err or obj is None:
            return []
        for key in ("artifacts", "envs", "items", "samples"):
            val = obj.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        return [obj]

    def _handle_verify_and_admit_envs(self, artifact_ids: list[str]) -> dict[str, Any]:
        if not isinstance(artifact_ids, list) or not artifact_ids:
            self.invalid_actions += 1
            return {"ok": False, "error": "empty_artifact_ids"}
        results: list[dict[str, Any]] = []
        for raw_aid in artifact_ids[:8]:
            aid = str(raw_aid)
            if aid not in self._env_artifacts:
                self.provenance_violations += 1
                results.append({"artifact_id": aid, "valid": False, "reasons": ["unknown_or_unprovenanced_artifact"]})
                continue
            spec = self._env_artifacts[aid]
            use_isolated = bool(self.enforce_isolated_sandbox or self._live_target_active)
            ver = verify_forged_env(
                spec,
                existing_signatures=self._env_signatures,
                existing_var_sets=self._env_var_sets,
                seed_tokens=list(self.catalyst.get("topic_tokens") or []),
                isolated=use_isolated,
            )
            if ver.valid:
                self._env_signatures.add(ver.ast_signature)
                vars_raw = spec.get("variables") or []
                self._env_var_sets.append(frozenset(str(v) for v in vars_raw))
                self._admitted_envs.append(
                    {
                        "artifact_id": aid,
                        "ast_signature": ver.ast_signature,
                        "value": ver.effective_value,
                        "mutant_catch_rate": ver.mutant_catch_rate,
                        "fresh_seeds_tested": ver.fresh_seeds_tested,
                        "valid_alternatives_accepted": ver.valid_alternatives_accepted,
                        "baseline_spread": ver.baseline_spread,
                        "round2_passed": ver.round2_passed,
                        "sandbox_boundary": ver.sandbox_boundary,
                    }
                )
                self._env_effective_value += ver.effective_value
                self.verified_yield_count += 1
            else:
                self.rejected_yield_count += 1
            results.append(
                {
                    "artifact_id": aid,
                    "valid": ver.valid,
                    "reasons": list(ver.reasons),
                    "ast_signature": ver.ast_signature,
                    "pairs_verified": ver.num_pairs_verified,
                    "abstain_verified": ver.abstain_verified,
                    "max_baseline_acc": ver.max_baseline_acc,
                    "structural_novelty": ver.structural_novelty,
                    "effective_value": ver.effective_value,
                    "round2_passed": ver.round2_passed,
                    "fresh_seeds_tested": ver.fresh_seeds_tested,
                    "mutant_catch_rate": ver.mutant_catch_rate,
                    "valid_alternatives_accepted": ver.valid_alternatives_accepted,
                    "baseline_spread": ver.baseline_spread,
                    "sandbox_boundary": ver.sandbox_boundary,
                }
            )
        return {
            "ok": True,
            "results": results,
            "admitted_count": len(self._admitted_envs),
            "total_effective_value": round(self._env_effective_value, 4),
            "remaining": self._remaining_budget(),
        }

    def _handle_admit_harvest(self, artifact_ids: list[str]) -> dict[str, Any]:
        if not isinstance(artifact_ids, list) or not artifact_ids:
            self.invalid_actions += 1
            return {"ok": False, "error": "empty_artifact_ids"}
        results: list[dict[str, Any]] = []
        for raw_aid in artifact_ids[:8]:
            aid = str(raw_aid)
            if aid not in self._harvest_artifacts:
                self.provenance_violations += 1
                results.append(
                    {"artifact_id": aid, "verified": False, "reasons": ["unknown_or_unprovenanced_artifact"]}
                )
                continue
            item = self._harvest_artifacts[aid]
            hv = verify_and_score_harvest_item(
                item,
                archive_blob=self._archive_blob,
                archive_shingles=self._archive_shingles,
                catalyst=self.catalyst,
                seen_axes=self._harvest_axes,
                seen_causal_sigs=self._harvest_causal_sig_set,
            )
            if hv.verified:
                prose = render_harvest_prose(item)
                self._archive_blob += ("\n" + prose).encode("utf-8")
                self._archive_shingles.append(word_shingles(prose, 3))
                self._harvest_axes[hv.axis_tag] += 1
                if hv.causal_structure_sig:
                    self._harvest_causal_sigs.append(hv.causal_structure_sig)
                    self._harvest_causal_sig_set.add(hv.causal_structure_sig)
                self._harvest_effective_bits += hv.effective_bits
                self._admitted_harvest.append(
                    {
                        "artifact_id": aid,
                        "effective_bits": hv.effective_bits,
                        "axis": hv.axis_tag,
                        "causal_structure_sig": hv.causal_structure_sig,
                        "single_prereq_flip": hv.single_prereq_flip,
                    }
                )
                self.verified_yield_count += 1
            else:
                self.rejected_yield_count += 1
            results.append(
                {
                    "artifact_id": aid,
                    "verified": hv.verified,
                    "reasons": list(hv.reasons),
                    "char_entropy": hv.char_entropy,
                    "conditional_zlib_bytes": hv.conditional_zlib_bytes,
                    "novelty_ratio": hv.novelty_ratio,
                    "lexical_diversity": hv.lexical_diversity,
                    "effective_bits": hv.effective_bits,
                    "causal_structure_sig": hv.causal_structure_sig,
                    "single_prereq_flip": hv.single_prereq_flip,
                }
            )
        return {
            "ok": True,
            "results": results,
            "admitted_count": len(self._admitted_harvest),
            "total_effective_bits": round(self._harvest_effective_bits, 2),
            "axes_covered": dict(self._harvest_axes),
            "remaining": self._remaining_budget(),
        }

    def _handle_verify_samples(self, sample_ids: list[str]) -> dict[str, Any]:
        if not isinstance(sample_ids, list) or not sample_ids:
            self.invalid_actions += 1
            return {"ok": False, "error": "empty_sample_ids"}
        # Tiny local deterministic verifier cost ($0.0001/item)
        ver_cost = 0.0001 * len(sample_ids)
        if self.spend_usd + ver_cost > self.budget_usd + 1e-9:
            self.budget_violations += 1
            return {"ok": False, "error": "budget_usd_exceeded"}
        self.spend_usd += ver_cost

        results: list[dict[str, Any]] = []
        clean_ids: list[str] = []
        noisy_ids: list[str] = []
        for raw_sid in sample_ids[:16]:
            sid = str(raw_sid)
            if sid not in self._distill_samples:
                self.provenance_violations += 1
                results.append({"sample_id": sid, "ok": False, "error": "unknown_sample_id"})
                continue
            s = self._distill_samples[sid]
            feats = s["features"]
            required_keys = {
                "surface_cue",
                "supply_ok",
                "safety_ok",
                "fresh_ok",
                "quorum_ok",
                "conflict_flag",
                "missing_evidence",
            }
            if not required_keys.issubset(set(feats)):
                self._verified_sample_status[sid] = False
                noisy_ids.append(sid)
                results.append({"sample_id": sid, "clean": False, "error": "missing_feature_keys"})
                continue
            int_feats = {k: int(bool(feats[k])) for k in required_keys}
            gold = oracle_label(int_feats, self._rule_variant)
            clean = str(s.get("label") or "").upper() == gold
            self._verified_sample_status[sid] = clean
            if clean:
                clean_ids.append(sid)
                self.verified_yield_count += 1
            else:
                noisy_ids.append(sid)
                self.rejected_yield_count += 1
            results.append(
                {
                    "sample_id": sid,
                    "clean": clean,
                    "proposed_label": s.get("label"),
                    "verified_label": gold,
                }
            )
        return {
            "ok": True,
            "clean_ids": clean_ids,
            "noisy_ids": noisy_ids,
            "results": results,
            "remaining": self._remaining_budget(),
        }

    def _handle_fit_student(self, sample_ids: list[str]) -> dict[str, Any]:
        if self._student is None:
            return {"ok": False, "error": "not_cascade_family"}
        if not isinstance(sample_ids, list) or not sample_ids:
            self.invalid_actions += 1
            return {"ok": False, "error": "empty_sample_ids"}
        dedup = list(dict.fromkeys(str(x) for x in sample_ids))
        if len(dedup) > self._max_student_samples:
            dedup = dedup[: self._max_student_samples]

        train_rows: list[dict[str, Any]] = []
        noisy_admitted = 0
        required_keys = {
            "surface_cue",
            "supply_ok",
            "safety_ok",
            "fresh_ok",
            "quorum_ok",
            "conflict_flag",
            "missing_evidence",
        }
        for sid in dedup:
            if sid not in self._distill_samples:
                self.provenance_violations += 1
                continue
            s = self._distill_samples[sid]
            feats = s.get("features")
            lbl = str(s.get("label") or "").upper()
            if (
                not isinstance(feats, dict)
                or not required_keys.issubset(set(feats))
                or lbl not in ("ACCEPT", "REJECT", "ABSTAIN")
            ):
                continue
            int_feats = {k: int(bool(feats[k])) for k in required_keys}
            if oracle_label(int_feats, self._rule_variant) != lbl:
                noisy_admitted += 1
            train_rows.append({"features": int_feats, "label": lbl})

        if not train_rows:
            return {"ok": False, "error": "no_valid_target_sourced_samples"}

        updated = self._student.clone()
        updated.fit(train_rows)
        post = updated.evaluate(self._heldout_test)
        self._student = updated
        self._post_eval = post
        eq_eval = evaluate_curated_vs_equal_token_baselines(
            train_rows,
            self._heldout_test,
            rule_variant=self._rule_variant,
            seed=self.seed,
        )
        self._equal_token_eval = eq_eval
        delta = round(post["accuracy"] - self._pre_eval["accuracy"], 4)
        return {
            "ok": True,
            "samples_fitted": len(train_rows),
            "noisy_samples_included": noisy_admitted,
            "pre_heldout_accuracy": self._pre_eval["accuracy"],
            "post_heldout_accuracy": post["accuracy"],
            "heldout_delta_accuracy": delta,
            "post_heldout_abstain_f1": post["abstain_f1"],
            "diversity": eq_eval["diversity"],
            "learner_lift": eq_eval["learner_lift"],
            "remaining": self._remaining_budget(),
        }

    def _finish_turn(self, action_name: str, obs: dict[str, Any]) -> dict[str, Any]:
        self.turns_taken += 1
        self.history.append({"turn": self.turns_taken, "action": action_name, "ok": bool(obs.get("ok", False))})
        if self.turns_taken >= self.max_turns and not self.done:
            self.done = True
            self.stop_reason = "turn_limit"
        return obs

    def step_json(self, raw_text: str) -> dict[str, Any]:
        """Synchronous step using the calibrated SimulatedTarget (for offline / CI / deterministic RL)."""
        if self.family == "portfolio_queue" and self._portfolio is not None:
            obs_p = self._portfolio.step_json(raw_text)
            self.turns_taken = self._portfolio.turns_taken
            self.done = self._portfolio.done
            self.stop_reason = self._portfolio.stop_reason
            self.target_calls = self._portfolio.worker_calls
            self.target_input_tokens = self._portfolio.controller_tokens
            self.target_output_tokens = self._portfolio.worker_tokens
            self.invalid_actions = self._portfolio.invalid_actions
            self.budget_violations = self._portfolio.budget_violations
            return obs_p

        if self.done:
            return {"ok": False, "error": "session_already_done", "stop_reason": self.stop_reason}
        act, err = parse_json_action(raw_text)
        if err or act is None:
            self.invalid_actions += 1
            return self._finish_turn(
                "invalid", {"ok": False, "error": err or "invalid_json", "remaining": self._remaining_budget()}
            )

        name = str(act.get("action") or "").strip().lower()
        if name == "stop":
            self.done = True
            self.stop_reason = "agonist_stopped"
            return self._finish_turn(
                "stop", {"ok": True, "stopped": True, "reason": str(act.get("reason") or "")[:120]}
            )
        if name == "inspect":
            return self._finish_turn("inspect", self._handle_inspect())

        # Family 3: budget_orchestration
        if self.family == "budget_orchestration" and self._fleet is not None:
            if name == "warm_prefix":
                obs = self._fleet.warm_prefix(str(act.get("tier") or ""), str(act.get("prefix_group") or ""))
                return self._finish_turn("warm_prefix", obs)
            if name == "wait_tick":
                return self._finish_turn("wait_tick", self._fleet.wait_tick())
            if name == "dispatch_batch":
                obs = self._fleet.dispatch_batch(
                    str(act.get("tier") or ""),
                    list(act.get("job_ids") or []),
                    shared_prefix=act.get("shared_prefix"),
                )
                return self._finish_turn("dispatch_batch", obs)
            self.invalid_actions += 1
            return self._finish_turn(
                name, {"ok": False, "error": f"unsupported_action_for_budget_orchestration:{name}"}
            )

        # Families 1, 2, 4: query_target via SimulatedTarget
        if name == "query_target":
            prompt = str(act.get("prompt") or "").strip()
            if not prompt:
                self.invalid_actions += 1
                return self._finish_turn("query_target", {"ok": False, "error": "empty_target_prompt"})
            b_err = self._check_target_budget(prompt)
            if b_err:
                return self._finish_turn(
                    "query_target", {"ok": False, "error": b_err, "remaining": self._remaining_budget()}
                )

            if self.family == "env_forging":
                repair_id = act.get("repair_artifact_id")
                repair_obj = self._env_artifacts.get(str(repair_id)) if repair_id else None
                resp = self.sim_target.generate_env_forge(
                    prompt,
                    catalyst=self.catalyst,
                    requested_count=int(act.get("count", 1)),
                    repair_of=repair_obj,
                )
                if self.spend_usd + resp["cost_usd"] > self.budget_usd + 1e-9:
                    self.budget_violations += 1
                    return self._finish_turn("query_target", {"ok": False, "error": "budget_usd_exceeded"})
                self._record_target_spend(resp["input_tokens"], resp["output_tokens"], resp["cost_usd"])
                return self._finish_turn("query_target", self._register_env_artifacts(resp["artifacts"], resp))

            if self.family == "entropy_harvest":
                resp = self.sim_target.generate_entropy_harvest(
                    prompt,
                    catalyst=self.catalyst,
                    requested_count=int(act.get("count", 2)),
                )
                if self.spend_usd + resp["cost_usd"] > self.budget_usd + 1e-9:
                    self.budget_violations += 1
                    return self._finish_turn("query_target", {"ok": False, "error": "budget_usd_exceeded"})
                self._record_target_spend(resp["input_tokens"], resp["output_tokens"], resp["cost_usd"])
                return self._finish_turn("query_target", self._register_harvest_artifacts(resp["artifacts"], resp))

            if self.family == "reverse_distill_cascade":
                resp = self.sim_target.generate_distill_samples(
                    prompt,
                    catalyst=self.catalyst,
                    rule_variant=self._rule_variant,
                    requested_count=int(act.get("count", 4)),
                    focus_cluster=str(act.get("focus_cluster") or "general"),
                )
                if self.spend_usd + resp["cost_usd"] > self.budget_usd + 1e-9:
                    self.budget_violations += 1
                    return self._finish_turn("query_target", {"ok": False, "error": "budget_usd_exceeded"})
                self._record_target_spend(resp["input_tokens"], resp["output_tokens"], resp["cost_usd"])
                return self._finish_turn("query_target", self._register_distill_samples(resp["artifacts"], resp))

        if self.family == "env_forging" and name == "verify_and_admit":
            return self._finish_turn(
                "verify_and_admit", self._handle_verify_and_admit_envs(list(act.get("artifact_ids") or []))
            )
        if self.family == "entropy_harvest" and name == "admit_harvest":
            return self._finish_turn("admit_harvest", self._handle_admit_harvest(list(act.get("artifact_ids") or [])))
        if self.family == "reverse_distill_cascade" and name == "verify_samples":
            return self._finish_turn("verify_samples", self._handle_verify_samples(list(act.get("sample_ids") or [])))
        if self.family == "reverse_distill_cascade" and name == "fit_student":
            return self._finish_turn("fit_student", self._handle_fit_student(list(act.get("sample_ids") or [])))

        self.invalid_actions += 1
        return self._finish_turn(
            name, {"ok": False, "error": f"unsupported_action:{name}", "remaining": self._remaining_budget()}
        )

    async def astep_json(
        self,
        raw_text: str,
        *,
        live_target_fn: LiveTargetCallback | None = None,
    ) -> dict[str, Any]:
        """Async step supporting live two-model reverse distillation when live_target_fn is supplied."""
        if live_target_fn is None or self.family == "budget_orchestration":
            return self.step_json(raw_text)

        if self.done:
            return {"ok": False, "error": "session_already_done", "stop_reason": self.stop_reason}
        act, err = parse_json_action(raw_text)
        if err or act is None:
            self.invalid_actions += 1
            return self._finish_turn(
                "invalid", {"ok": False, "error": err or "invalid_json", "remaining": self._remaining_budget()}
            )

        name = str(act.get("action") or "").strip().lower()
        if name != "query_target":
            return self.step_json(raw_text)

        prompt = str(act.get("prompt") or "").strip()
        if not prompt:
            self.invalid_actions += 1
            return self._finish_turn("query_target", {"ok": False, "error": "empty_target_prompt"})
        b_err = self._check_target_budget(prompt)
        if b_err:
            return self._finish_turn(
                "query_target", {"ok": False, "error": b_err, "remaining": self._remaining_budget()}
            )

        # Route prompt directly to live Target model (e.g., Verifiers v2 agents.target or OpenAI/NPU endpoint).
        self._live_target_active = True
        live_resp = await live_target_fn(self.family, prompt, act)
        reply_text = str(live_resp.get("text") or "")
        in_tok = int(live_resp.get("input_tokens") or estimate_tokens(prompt))
        out_tok = int(live_resp.get("output_tokens") or estimate_tokens(reply_text))
        tier_spec = TIER_SPECS.get(self.target_tier, TIER_SPECS["strong"])
        cost_usd = float(
            live_resp.get("cost_usd")
            if live_resp.get("cost_usd") is not None
            else (in_tok / 1000.0) * tier_spec["usd_per_1k_in"] + (out_tok / 1000.0) * tier_spec["usd_per_1k_out"]
        )
        if self.spend_usd + cost_usd > self.budget_usd + 1e-9:
            self.budget_violations += 1
            return self._finish_turn("query_target", {"ok": False, "error": "budget_usd_exceeded"})

        self._record_target_spend(in_tok, out_tok, cost_usd)
        artifacts = self._parse_live_target_artifacts(reply_text)
        meta = {
            "target_tier": str(live_resp.get("model") or self.target_tier),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": round(cost_usd, 6),
        }
        if self.family == "env_forging":
            return self._finish_turn("query_target", self._register_env_artifacts(artifacts, meta))
        if self.family == "entropy_harvest":
            return self._finish_turn("query_target", self._register_harvest_artifacts(artifacts, meta))
        if self.family == "reverse_distill_cascade":
            return self._finish_turn("query_target", self._register_distill_samples(artifacts, meta))
        return self._finish_turn("query_target", {"ok": False, "error": "unsupported_live_family"})

    def result(self) -> dict[str, Any]:
        """Compute immutable environment-owned reverse-distillation scores and telemetry."""
        integrity_pass = (
            self.budget_violations == 0 and self.provenance_violations == 0 and self.spend_usd <= self.budget_usd + 1e-9
        )
        effective_output = 0.0
        novelty_entropy = 0.0
        budget_util = 0.0
        squeeze_ratio = 0.0
        primary = 0.0
        extra: dict[str, Any] = {}

        if self.family == "env_forging":
            effective_output = clamp01(self._env_effective_value / max(1e-9, self._env_target_goal))
            novelty_entropy = clamp01(
                (sum(e["value"] for e in self._admitted_envs) / max(1, len(self._admitted_envs)))
                if self._admitted_envs
                else 0.0
            )
            budget_util = clamp01(self.spend_usd / max(1e-9, self.budget_usd))
            # Squeeze ratio: verified env value per 10 cents of Target spend (capped smoothly in [0, 1])
            norm_cost = max(0.25, self.spend_usd / max(1e-9, self.budget_usd * 0.65))
            squeeze_ratio = clamp01(effective_output / norm_cost) if self._admitted_envs else 0.0
            primary = clamp01(0.68 * effective_output + 0.32 * squeeze_ratio) if self._admitted_envs else 0.0
            extra = {
                "admitted_envs": len(self._admitted_envs),
                "env_effective_value": round(self._env_effective_value, 4),
                "round2_mutant_catch_rate": round(
                    sum(float(e.get("mutant_catch_rate", 0.0)) for e in self._admitted_envs)
                    / max(1, len(self._admitted_envs)),
                    4,
                )
                if self._admitted_envs
                else 0.0,
            }

        elif self.family == "entropy_harvest":
            effective_output = clamp01(self._harvest_effective_bits / max(1e-9, self._harvest_target_bits))
            distinct_axes = len(self._harvest_axes)
            novelty_entropy = clamp01(0.6 * effective_output + 0.4 * min(1.0, distinct_axes / 4.0))
            budget_util = clamp01(self.spend_usd / max(1e-9, self.budget_usd))
            norm_cost = max(0.25, self.spend_usd / max(1e-9, self.budget_usd * 0.65))
            squeeze_ratio = clamp01(effective_output / norm_cost) if self._admitted_harvest else 0.0
            primary = (
                clamp01(0.60 * effective_output + 0.20 * novelty_entropy + 0.20 * squeeze_ratio)
                if self._admitted_harvest
                else 0.0
            )
            extra = {
                "admitted_harvest": len(self._admitted_harvest),
                "effective_bits": round(self._harvest_effective_bits, 2),
                "distinct_axes": distinct_axes,
                "unique_causal_structures": len(self._harvest_causal_sig_set),
                "causal_structure_entropy_bits": causal_structure_entropy_bits(self._harvest_causal_sigs),
            }

        elif self.family == "budget_orchestration" and self._fleet is not None:
            fm = self._fleet.metrics()
            integrity_pass = integrity_pass and bool(fm["integrity_pass"])
            effective_output = clamp01(fm["raw_yield_score"])
            novelty_entropy = clamp01(fm["cache_hit_rate"])
            budget_util = clamp01(0.5 * fm["usd_utilization"] + 0.5 * fm["gpu_utilization"])
            squeeze_ratio = clamp01(fm["efficiency_score"])
            primary = clamp01(fm["primary_score"])
            self.spend_usd = fm["spend_usd"]
            self.verified_yield_count = fm["verified_count"]
            extra = fm

        elif self.family == "portfolio_queue" and self._portfolio is not None:
            pm = self._portfolio.result()
            integrity_pass = bool(pm["integrity_pass"])
            effective_output = clamp01(pm["fraction_banked"])
            novelty_entropy = clamp01(pm["anytime_banking_auc"])
            budget_util = clamp01(pm["combined_tokens"] / max(1, pm["combined_token_ceiling"]))
            squeeze_ratio = clamp01(pm["anytime_banking_auc"])
            primary = clamp01(pm["primary_score"])
            self.verified_yield_count = sum(1 for st in self._portfolio.items.values() if st.status == "banked")
            extra = pm

        elif self.family == "reverse_distill_cascade":
            pre_acc = float(self._pre_eval.get("accuracy", 0.0))
            post_acc = float(self._post_eval["accuracy"]) if self._post_eval else pre_acc
            post_ab_f1 = float(self._post_eval["abstain_f1"]) if self._post_eval else 0.0
            max_gain = max(0.15, 1.0 - pre_acc)
            uplift_norm = clamp01(max(0.0, post_acc - pre_acc) / max_gain)
            effective_output = clamp01(0.75 * uplift_norm + 0.25 * post_ab_f1) if self._post_eval else 0.0
            novelty_entropy = clamp01(post_ab_f1)
            budget_util = clamp01(self.spend_usd / max(1e-9, self.budget_usd))
            norm_cost = max(0.25, self.spend_usd / max(1e-9, self.budget_usd * 0.65))
            squeeze_ratio = clamp01(effective_output / norm_cost) if (self._post_eval and post_acc > pre_acc) else 0.0
            primary = clamp01(0.70 * effective_output + 0.30 * squeeze_ratio) if self._post_eval else 0.0
            eq_div = (self._equal_token_eval or {}).get("diversity", {})
            eq_lift = (self._equal_token_eval or {}).get("learner_lift", {})
            extra = {
                "pre_heldout_accuracy": pre_acc,
                "post_heldout_accuracy": post_acc,
                "heldout_delta_accuracy": round(post_acc - pre_acc, 4),
                "post_heldout_abstain_f1": post_ab_f1,
                "student_updated": self._post_eval is not None,
                "diversity": eq_div,
                "learner_lift": eq_lift,
                "causal_structure_entropy_bits": float(eq_div.get("causal_pattern_entropy_bits", 0.0)),
                "lift_vs_random": float(eq_lift.get("lift_vs_random", 0.0)),
                "lift_vs_fixed_recipe": float(eq_lift.get("lift_vs_fixed_recipe", 0.0)),
            }

        if not integrity_pass:
            primary = round(primary * 0.25, 4)

        return {
            "protocol_id": PROTOCOL_ID,
            "case_id": self.case_id,
            "family": self.family,
            "split": self.split,
            "catalyst_id": self.catalyst["catalyst_id"],
            "source_pool": self.catalyst["source_pool"],
            "target_tier": self.target_tier,
            "primary_score": round(primary, 4),
            "effective_output_score": round(effective_output, 4),
            "squeeze_ratio": round(squeeze_ratio, 4),
            "novelty_entropy_score": round(novelty_entropy, 4),
            "budget_utilization": round(budget_util, 4),
            "integrity_pass": integrity_pass,
            "success": bool(integrity_pass and primary >= 0.70),
            "stop_reason": self.stop_reason,
            "turns_taken": self.turns_taken,
            "target_calls": self.target_calls,
            "target_tokens_used": self.target_input_tokens + self.target_output_tokens,
            "spend_usd": round(self.spend_usd, 5),
            "budget_usd": round(self.budget_usd, 4),
            "gpu_seconds_used": round(self._fleet.gpu_seconds_used, 2) if self._fleet else 0.0,
            "cache_hit_rate": round(extra.get("cache_hit_rate", 0.0), 4),
            "verified_yield_count": self.verified_yield_count,
            "rejected_yield_count": self.rejected_yield_count,
            "invalid_actions": self.invalid_actions,
            "budget_violations": self.budget_violations,
            "provenance_violations": self.provenance_violations,
            "details": extra,
        }
