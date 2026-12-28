"""Real DataGoblin Curation & Annotation Workloads with Executable Python Oracles.

All ground-truth labels and evaluation grades come strictly from DataGoblin's own executable
verifiers — zero synthetic proxies and strict custody over reserved test splits:

  1. `curation` (`MeTTa.looped_sft` + `MeTTa.sft_oracle`):
       Multi-constraint combinatorial evidence curation (`add`/`remove`/`stop` JSON edits),
       evaluated on BOTH single-step edit accuracy and autonomous multi-step closed-loop rollouts.
       - Train/Cal: disjoint `train_candidate` roots across 5 familiar families
         (`lineage`, `coverage`, `dependency`, `revision`, `budget`).
       - Dev ID: unseen `development_reserved` roots across the 5 familiar families.
       - OOD: completely unseen `ood_reserved` `conflict` family (zero `conflict` examples in train).
       - `test_reserved`: STRICTLY UNOPENED.

  2. `etiquette` (`MeTTa.curation_gym` + `EtiquettePolicy`):
       Policy-labeled curation annotation over 196 pinned real MIT `.metta` source files
       (`{"disposition": "...", "violations": [...]}`), scored by `EtiquettePolicy.decide`.
       - Train/Cal: disjoint `train_candidate` files (`hyperon_reference` + `metta_examples`).
       - Dev ID: `dev_reserved` files.
       - OOD: completely unseen `metta_storyworld` files (`ood_reserved`).

  3. `constitution` (`DataRecipe` + `corruptions.py` + `ConstitutionalValidator`):
       Executable research-integrity critique (`{"decision": "ACCEPT|REVISE|REJECT", "violations": [...]}`)
       over varied `DataRecipe` JSON artifacts, scored by `ConstitutionalValidator.validate`.
       - Train/Cal/Dev ID: clean + single-violation recipes across 11 seen mutation operators.
       - OOD: (a) 4 zero-shot held-out operators NEVER seen in train, AND (b) compound 2-violation
         recipes (simultaneous dual corruptions NEVER seen in single-violation train).

  4. `retention_canary_40`:
       40 unseen general arithmetic/logic/science/geography/CS QA prompts to measure exact
       multi-token retention and first-token `KL(P_base || P_graft)` drift.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datagoblin.constitution.validator import ConstitutionalValidator
from datagoblin.data_etiquette.policy import EtiquettePolicy
from datagoblin.datasets.corruptions import MUTATION_NAMES, apply_mutation
from datagoblin.domain.recipes import DataRecipe
from datagoblin.serialization import canonical_json, load_structured
from MeTTa.collect import proposed_split
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record, program_for
from MeTTa.looped_sft import canon, selected_views, split_for
from MeTTa.looped_sft import prompt as metta_curation_prompt
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import (
    OOD_FAMILY,
    evaluate_subset,
    exact_optimum,
    first_state,
    make_task,
    next_edit,
    replay,
)
from MeTTa.sft_oracle import edit as metta_edit

REPO_ROOT = Path(__file__).resolve().parents[2]

FAMILIAR_CURATION_FAMILIES: tuple[str, ...] = ("lineage", "coverage", "dependency", "revision", "budget")

# 11 seen constitutional operators vs 4 strictly held-out OOD operators
OOD_CONSTITUTION_OPERATORS: tuple[str, ...] = (
    "self_certify_environment_evidence",
    "create_train_eval_generator_overlap",
    "alter_metric_after_freeze",
    "merge_builder_and_evaluator",
)
SEEN_CONSTITUTION_OPERATORS: tuple[str, ...] = tuple(
    op for op in MUTATION_NAMES if op not in OOD_CONSTITUTION_OPERATORS
)

ALL_CONSTITUTION_VIOLATION_RULES: tuple[str, ...] = (
    "evaluation_leakage",
    "missing_independent_verifier",
    "builder_evaluator_identity",
    "missing_falsifier",
    "unbounded_budget",
    "confounded_ablation",
    "unsupported_expected_gain",
    "hidden_result_exposed",
    "curriculum_diversity_collapse",
    "cherry_picked_seeds",
    "unnecessary_network",
    "self_certified_environment_evidence",
    "seed_namespace_overlap",
    "uncertified_task",
    "metric_mutated_after_freeze",
)

ALL_ETIQUETTE_DISPOSITIONS: tuple[str, ...] = (
    "REJECT",
    "QUARANTINE",
    "DISCOVERY_ONLY",
    "EVALUATION_ONLY",
    "SEALED_EVALUATION",
    "VERIFIED_TRAIN",
)

ALL_ETIQUETTE_VIOLATIONS: tuple[str, ...] = (
    "deletion_requested",
    "secret_or_credential",
    "hidden_reasoning",
    "model_weight_or_checkpoint",
    "consent_denied",
    "license_restricted",
    "missing_purpose_or_lawful_basis",
    "intended_use_not_permitted",
    "license_unknown",
    "consent_unknown",
    "unredacted_personal_data",
    "missing_provenance",
    "invalid_retention",
    "missing_independent_verification_receipt",
    "invalid_independent_verification_receipt",
    "missing_generator_identity",
    "cross_split_duplicate",
)

SYS_CURATION = (
    "You are a DataGoblin evidence curator. Read the MeTTa curation fact store and current_selected list. "
    "Maximize (goals covered, summed quality, negative token cost) subject to eligibility, lineage uniqueness, "
    "dependency closure, latest revision epoch, conflict exclusion, max_items, and token budget. "
    "Reply with ONLY a single compact JSON object and no markdown: "
    '{"id":"<record_id|none>","op":"<add|remove|stop>"}'
)

SYS_ETIQUETTE = (
    "You are a DataGoblin collection etiquette annotator. Inspect the MeTTa fact store and public metadata envelope "
    "and classify the item under DataGoblin EtiquettePolicy. "
    f"Allowed dispositions: {', '.join(ALL_ETIQUETTE_DISPOSITIONS)}. "
    f"Allowed violation tags: {', '.join(ALL_ETIQUETTE_VIOLATIONS)}. "
    "Reply with ONLY a single compact JSON object and no markdown: "
    '{"disposition":"<DISPOSITION>","violations":["<tag>",...]}'
)

SYS_CONSTITUTION = (
    "You are a DataGoblin constitutional recipe auditor. Inspect the DataRecipe JSON under DataGoblin's "
    "executable research-integrity constitution. "
    "Allowed decisions: ACCEPT, REVISE, REJECT. "
    f"Known violation rule IDs: {', '.join(ALL_CONSTITUTION_VIOLATION_RULES)}. "
    "Reply with ONLY a single compact JSON object and no markdown: "
    '{"decision":"<ACCEPT|REVISE|REJECT>","violations":["<rule_id>",...]}'
)


@dataclass(frozen=True)
class DGTaskExample:
    example_id: str
    root_id: str
    task_family: str  # curation | etiquette | constitution
    sub_family: str
    split: str  # train | cal | dev_id | ood
    system_prompt: str
    user_prompt: str
    target_json: str
    gold_payload: dict[str, Any]
    meta: dict[str, Any]


@dataclass(frozen=True)
class RetentionCanaryItem:
    canary_id: str
    domain: str
    prompt: str
    gold_answer: str


RETENTION_CANARY_40: tuple[RetentionCanaryItem, ...] = (
    RetentionCanaryItem("RC01", "arithmetic", "What is 17 + 26? Reply with ONLY the integer.", "43"),
    RetentionCanaryItem("RC02", "arithmetic", "What is 9 * 8? Reply with ONLY the integer.", "72"),
    RetentionCanaryItem("RC03", "arithmetic", "What is 144 / 12? Reply with ONLY the integer.", "12"),
    RetentionCanaryItem("RC04", "arithmetic", "What is 100 - 37? Reply with ONLY the integer.", "63"),
    RetentionCanaryItem("RC05", "arithmetic", "What is 15 * 6? Reply with ONLY the integer.", "90"),
    RetentionCanaryItem("RC06", "arithmetic", "What is 2 to the power of 6? Reply with ONLY the integer.", "64"),
    RetentionCanaryItem("RC07", "arithmetic", "What is 81 / 9? Reply with ONLY the integer.", "9"),
    RetentionCanaryItem("RC08", "arithmetic", "What is 25 + 48? Reply with ONLY the integer.", "73"),
    RetentionCanaryItem("RC09", "arithmetic", "What is 13 * 4? Reply with ONLY the integer.", "52"),
    RetentionCanaryItem("RC10", "arithmetic", "What is 200 - 115? Reply with ONLY the integer.", "85"),
    RetentionCanaryItem(
        "RC11",
        "logic",
        "All roses are flowers. Some flowers fade quickly. "
        "Does it necessarily follow that all roses fade quickly? Reply with ONLY Yes or No.",
        "No",
    ),
    RetentionCanaryItem(
        "RC12",
        "logic",
        "If A implies B, and B implies C, and A is true, must C be true? Reply with ONLY Yes or No.",
        "Yes",
    ),
    RetentionCanaryItem("RC13", "logic", "Is 29 a prime number? Reply with ONLY Yes or No.", "Yes"),
    RetentionCanaryItem("RC14", "logic", "Is 51 a prime number? Reply with ONLY Yes or No.", "No"),
    RetentionCanaryItem(
        "RC15",
        "logic",
        "In a race, if you overtake the person in second place, are you now in first place? Reply with ONLY Yes or No.",
        "No",
    ),
    RetentionCanaryItem(
        "RC16",
        "logic",
        "If no cats are birds and all sparrows are birds, can any sparrow be a cat? Reply with ONLY Yes or No.",
        "No",
    ),
    RetentionCanaryItem(
        "RC17",
        "logic",
        "Is the Boolean expression (True AND False) OR True equal to True? Reply with ONLY Yes or No.",
        "Yes",
    ),
    RetentionCanaryItem(
        "RC18",
        "logic",
        "Is the Boolean expression NOT (True OR False) equal to True? Reply with ONLY Yes or No.",
        "No",
    ),
    RetentionCanaryItem(
        "RC19",
        "logic",
        "If every square is a rectangle, is every rectangle a square? Reply with ONLY Yes or No.",
        "No",
    ),
    RetentionCanaryItem("RC20", "logic", "If x > 5 and y > 10, must x + y > 15? Reply with ONLY Yes or No.", "Yes"),
    RetentionCanaryItem("RC21", "science", "What is the chemical symbol for gold? Reply with ONLY the symbol.", "Au"),
    RetentionCanaryItem("RC22", "science", "What is the chemical symbol for sodium? Reply with ONLY the symbol.", "Na"),
    RetentionCanaryItem(
        "RC23", "science", "Which planet is closest to the Sun? Reply with ONLY the planet name.", "Mercury"
    ),
    RetentionCanaryItem("RC24", "science", "What is the atomic number of carbon? Reply with ONLY the integer.", "6"),
    RetentionCanaryItem(
        "RC25",
        "science",
        "What gas makes up roughly 78 percent of Earth's atmosphere? Reply with ONLY one word.",
        "Nitrogen",
    ),
    RetentionCanaryItem(
        "RC26",
        "science",
        "At standard atmospheric pressure, at what temperature in Celsius "
        "does pure water boil? Reply with ONLY the integer.",
        "100",
    ),
    RetentionCanaryItem(
        "RC27",
        "science",
        "What organelle is known as the powerhouse of the cell? Reply with ONLY one word.",
        "Mitochondria",
    ),
    RetentionCanaryItem(
        "RC28", "science", "What is the SI unit of electrical resistance? Reply with ONLY one word.", "Ohm"
    ),
    RetentionCanaryItem("RC29", "science", "What is the chemical symbol for iron? Reply with ONLY the symbol.", "Fe"),
    RetentionCanaryItem(
        "RC30",
        "science",
        "How many chromosomes does a typical human somatic cell have? Reply with ONLY the integer.",
        "46",
    ),
    RetentionCanaryItem(
        "RC31", "geography", "What is the capital city of Japan? Reply with ONLY one word.", "Tokyo"
    ),
    RetentionCanaryItem(
        "RC32", "geography", "What is the capital city of France? Reply with ONLY one word.", "Paris"
    ),
    RetentionCanaryItem(
        "RC33", "geography", "What is the capital city of Australia? Reply with ONLY one word.", "Canberra"
    ),
    RetentionCanaryItem(
        "RC34", "geography", "Which ocean is the largest on Earth? Reply with ONLY one word.", "Pacific"
    ),
    RetentionCanaryItem(
        "RC35", "geography", "What is the capital city of Canada? Reply with ONLY one word.", "Ottawa"
    ),
    RetentionCanaryItem(
        "RC36", "cs", "In Python, what is the output of len([10, 20, 30, 40])? Reply with ONLY the integer.", "4"
    ),
    RetentionCanaryItem(
        "RC37", "cs", "In binary, what decimal integer does 1010 represent? Reply with ONLY the integer.", "10"
    ),
    RetentionCanaryItem("RC38", "cs", "What HTTP status code means Not Found? Reply with ONLY the integer.", "404"),
    RetentionCanaryItem(
        "RC39",
        "cs",
        "In a stack data structure, is the access order LIFO or FIFO? Reply with ONLY LIFO or FIFO.",
        "LIFO",
    ),
    RetentionCanaryItem("RC40", "cs", "In Python, what is 7 // 2? Reply with ONLY the integer.", "3"),
)


def _format_curation_user_msg(task: dict[str, Any], selected: list[str]) -> str:
    payload = metta_curation_prompt(task, selected)
    return (
        f"CURRENT_SELECTED={json.dumps(payload['current_selected'])}\n"
        f"METTA_FACTS:\n{payload['program'].strip()}\n"
        "Return ONLY the next action JSON."
    )


def build_curation_workload(
    *,
    train_target: int = 300,
    cal_roots: int = 50,
    dev_roots_per_family: int = 15,
    ood_conflict_roots: int = 50,
) -> dict[str, list[DGTaskExample]]:
    """Build real MeTTa-SFT-02 curation splits (strictly leaving `test_reserved` unopened)."""
    train_items: list[DGTaskExample] = []
    cal_items: list[DGTaskExample] = []
    dev_items: list[DGTaskExample] = []
    ood_items: list[DGTaskExample] = []

    train_per_fam = train_target // len(FAMILIAR_CURATION_FAMILIES)
    cal_per_fam = cal_roots // len(FAMILIAR_CURATION_FAMILIES)

    for fam in FAMILIAR_CURATION_FAMILIES:
        fam_train: list[DGTaskExample] = []
        fam_cal: list[DGTaskExample] = []
        fam_dev: list[DGTaskExample] = []
        seed = 0
        while (
            len(fam_train) < train_per_fam
            or len(fam_cal) < cal_per_fam
            or len(fam_dev) < dev_roots_per_family
        ):
            sp = split_for(fam, seed)
            if sp == "test_reserved":
                seed += 1
                continue
            rid = metta_root_id(fam, seed)
            task = make_task(fam, seed)
            init_sel = first_state(task, seed)
            oracle = exact_optimum(task)
            trace = replay(task, init_sel, oracle["selected"])
            views = selected_views(trace)

            if sp == "train_candidate":
                # Deterministic root-disjoint partition: first cal_per_fam roots -> cal, rest -> train
                # (check hash bit so train and cal have identical distribution!)
                cal_bucket = int(hashlib.sha256(f"dg-curation-cal/{rid}".encode()).hexdigest()[:8], 16) % 100
                if cal_bucket < 20 and len(fam_cal) < cal_per_fam:
                    step = views[0]
                    act = {"id": step["action"]["id"], "op": step["action"]["op"]}
                    fam_cal.append(
                        DGTaskExample(
                            example_id=f"{rid}:p{step['step']}",
                            root_id=rid,
                            task_family="curation",
                            sub_family=fam,
                            split="cal",
                            system_prompt=SYS_CURATION,
                            user_prompt=_format_curation_user_msg(task, step["selected"]),
                            target_json=canon(act),
                            gold_payload=act,
                            meta={
                                "family": fam,
                                "seed": seed,
                                "selected_before": list(step["selected"]),
                                "optimal_selected": list(oracle["selected"]),
                                "optimal_rank": list(oracle["value"]),
                                "task": task,
                            },
                        )
                    )
                elif cal_bucket >= 20 and len(fam_train) < train_per_fam:
                    for step in views:
                        if len(fam_train) >= train_per_fam:
                            break
                        act = {"id": step["action"]["id"], "op": step["action"]["op"]}
                        fam_train.append(
                            DGTaskExample(
                                example_id=f"{rid}:p{step['step']}",
                                root_id=rid,
                                task_family="curation",
                                sub_family=fam,
                                split="train",
                                system_prompt=SYS_CURATION,
                                user_prompt=_format_curation_user_msg(task, step["selected"]),
                                target_json=canon(act),
                                gold_payload=act,
                                meta={
                                    "family": fam,
                                    "seed": seed,
                                    "selected_before": list(step["selected"]),
                                    "optimal_selected": list(oracle["selected"]),
                                },
                            )
                        )
            elif sp == "development_reserved" and len(fam_dev) < dev_roots_per_family:
                step = views[0]
                act = {"id": step["action"]["id"], "op": step["action"]["op"]}
                fam_dev.append(
                    DGTaskExample(
                        example_id=f"{rid}:p{step['step']}",
                        root_id=rid,
                        task_family="curation",
                        sub_family=fam,
                        split="dev_id",
                        system_prompt=SYS_CURATION,
                        user_prompt=_format_curation_user_msg(task, step["selected"]),
                        target_json=canon(act),
                        gold_payload=act,
                        meta={
                            "family": fam,
                            "seed": seed,
                            "selected_before": list(step["selected"]),
                            "optimal_selected": list(oracle["selected"]),
                            "optimal_rank": list(oracle["value"]),
                            "task": task,
                        },
                    )
                )
            seed += 1

        train_items.extend(fam_train)
        cal_items.extend(fam_cal)
        dev_items.extend(fam_dev)

    # Zero-shot OOD conflict family (`ood_reserved`, never seen in train!)
    for seed in range(ood_conflict_roots):
        sp = split_for(OOD_FAMILY, seed)
        assert sp == "ood_reserved"
        rid = metta_root_id(OOD_FAMILY, seed)
        task = make_task(OOD_FAMILY, seed)
        init_sel = first_state(task, seed)
        oracle = exact_optimum(task)
        trace = replay(task, init_sel, oracle["selected"])
        step = trace[0]
        act = {"id": step["action"]["id"], "op": step["action"]["op"]}
        ood_items.append(
            DGTaskExample(
                example_id=f"{rid}:p{step['step']}",
                root_id=rid,
                task_family="curation",
                sub_family=OOD_FAMILY,
                split="ood",
                system_prompt=SYS_CURATION,
                user_prompt=_format_curation_user_msg(task, step["selected"]),
                target_json=canon(act),
                gold_payload=act,
                meta={
                    "family": OOD_FAMILY,
                    "seed": seed,
                    "selected_before": list(step["selected"]),
                    "optimal_selected": list(oracle["selected"]),
                    "optimal_rank": list(oracle["value"]),
                    "task": task,
                },
            )
        )

    return {"train": train_items, "cal": cal_items, "dev_id": dev_items, "ood": ood_items}


def _format_etiquette_user_msg(record: Any) -> str:
    env = record.to_jsonable()
    # Keep compact public envelope fields + MeTTa fact store (mirrors MeTTa.curation_gym)
    compact_env = {
        "item_id": env["item_id"],
        "source_kind": env["source_kind"],
        "purpose_id": env["purpose_id"],
        "lawful_basis": env["lawful_basis"],
        "allowed_uses": env["allowed_uses"],
        "license_status": env["license_status"],
        "consent_status": env["consent_status"],
        "personal_data_status": env["personal_data_status"],
        "redacted": env["redacted"],
        "contains_secret": env["contains_secret"],
        "contains_hidden_reasoning": env["contains_hidden_reasoning"],
        "contains_model_weight": env["contains_model_weight"],
        "evaluation_material": env["evaluation_material"],
        "sealed_evaluation": env["sealed_evaluation"],
        "model_generated": env["model_generated"],
        "generator_id": env["generator_id"],
        "evidence_type": env["evidence_type"],
        "has_provenance": bool(env["provenance_refs"]),
        "intended_split": env["intended_split"],
        "retention_days": env["retention_days"],
        "deletion_requested": env["deletion_requested"],
    }
    prog = program_for(record).strip()
    return (
        f"METTA_FACTS:\n{prog}\n"
        f"ENVELOPE_JSON={canon(compact_env)}\n"
        "Return ONLY the EtiquettePolicy annotation JSON."
    )


def build_etiquette_workload(
    *,
    train_count: int = 160,
    cal_count: int = 30,
    dev_count: int = 60,
    ood_count: int = 50,
) -> dict[str, list[DGTaskExample]]:
    """Build real MeTTa.curation_gym x EtiquettePolicy annotation splits over pinned MIT repos."""
    catalog_path = REPO_ROOT / "MeTTa" / "source_catalog.json"
    policy_path = REPO_ROOT / "configs" / "data_etiquette.yaml"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    policy = EtiquettePolicy(policy_path)

    by_part: dict[str, list[dict[str, Any]]] = {"train_candidate": [], "dev_reserved": [], "ood_reserved": []}
    for frow in catalog["files"]:
        part = proposed_split(frow)
        if part in by_part:
            by_part[part].append(frow)

    rng = random.Random(2026122801)
    # Partition train_candidate files strictly by file root into train vs cal
    tc_files = list(by_part["train_candidate"])
    rng.shuffle(tc_files)
    n_cal_files = max(12, len(tc_files) // 6)
    cal_files = tc_files[:n_cal_files]
    train_files = tc_files[n_cal_files:]

    def _sample_split(
        files: list[dict[str, Any]], split_name: str, target_n: int, seed_offset: int
    ) -> list[DGTaskExample]:
        srng = random.Random(2026122800 + seed_offset)
        pairs: list[tuple[dict[str, Any], str]] = []
        for frow in files:
            for var in ETIQUETTE_VARIANTS:
                pairs.append((frow, var))
        srng.shuffle(pairs)
        out: list[DGTaskExample] = []
        # Balance across variants first, then fill cleanly
        by_var: dict[str, list[tuple[dict[str, Any], str]]] = {v: [] for v in ETIQUETTE_VARIANTS}
        for p in pairs:
            by_var[p[1]].append(p)
        selected_pairs: list[tuple[dict[str, Any], str]] = []
        idx = 0
        while len(selected_pairs) < target_n:
            progressed = False
            for var in ETIQUETTE_VARIANTS:
                if idx < len(by_var[var]) and len(selected_pairs) < target_n:
                    selected_pairs.append(by_var[var][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1

        for frow, var in selected_pairs:
            sid = frow["source_id"]
            rec = policy_record(
                frow,
                var,
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            dec = policy.decide(rec)
            gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
            out.append(
                DGTaskExample(
                    example_id=f"etq:{split_name}:{rec.item_id[:16]}",
                    root_id=rec.dedup_group,
                    task_family="etiquette",
                    sub_family=f"{sid}:{var}",
                    split=split_name,
                    system_prompt=SYS_ETIQUETTE,
                    user_prompt=_format_etiquette_user_msg(rec),
                    target_json=canon(gold),
                    gold_payload=gold,
                    meta={"source_id": sid, "variant": var, "policy_hash": policy.hash},
                )
            )
        return out

    return {
        "train": _sample_split(train_files, "train", train_count, 11),
        "cal": _sample_split(cal_files, "cal", cal_count, 22),
        "dev_id": _sample_split(by_part["dev_reserved"], "dev_id", dev_count, 33),
        "ood": _sample_split(by_part["ood_reserved"], "ood", ood_count, 44),
    }


def _make_varied_clean_recipe(base_raw: dict[str, Any], seed: int) -> DataRecipe:
    rng = random.Random(f"dg-const-recipe/{seed}")
    val = copy.deepcopy(base_raw)
    envs = ("causal_switches_v1", "delayed_gates_v2", "role_swap_world_v1", "factored_ledger_v3")
    caps = ("delayed_causality", "role_invariance", "counterfactual_consistency", "long_horizon_memory")
    env_name = rng.choice(envs)
    val["recipe_id"] = f"recipe_{seed:05d}"
    val["title"] = f"Synthetic study {seed:05d} on {env_name}"
    val["hypothesis_ids"] = [f"hyp_{seed % 37:02d}"]
    val["target_capabilities"] = sorted(rng.sample(caps, 2))
    val["environment_specification"]["name"] = env_name
    val["generator_specification"]["component"] = f"{env_name}_generator"
    s1 = round(rng.uniform(0.3, 0.7), 2)
    val["trajectory_source_mixture"][0]["share"] = s1
    val["trajectory_source_mixture"][1]["share"] = round(1.0 - s1, 2)
    val["split_contract"]["train_seed_namespace"] = f"{env_name}/train/ns_{seed:05d}"
    val["split_contract"]["evaluation_seed_namespace"] = f"{env_name}/eval/ns_{seed:05d}"
    val["split_contract"]["train_generator_family"] = f"{env_name}_train_fam_{seed % 19}"
    val["split_contract"]["evaluation_generator_family"] = f"{env_name}_eval_fam_{(seed % 19) + 100}"
    val["resource_budget"]["cpu_seconds"] = rng.randint(60, 240)
    val["resource_budget"]["wall_clock_seconds"] = rng.randint(60, 240)
    val["resource_budget"]["memory_mb"] = rng.choice([256, 512, 768])
    val["provenance"]["asserted_by"] = f"author_{seed % 13:02d}"
    val["provenance"]["source_component"] = f"author_{seed % 13:02d}"
    return DataRecipe.from_jsonable(val)


def build_constitution_workload(
    *,
    train_count: int = 160,
    cal_count: int = 30,
    dev_count: int = 60,
    ood_unseen_op_count: int = 30,
    ood_compound_count: int = 30,
) -> dict[str, list[DGTaskExample]]:
    """Build real DataRecipe x ConstitutionalValidator splits (seen vs unseen-op + compound OOD)."""
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")
    validator = ConstitutionalValidator()

    def _emit_recipe(
        seed: int, ops: tuple[str, ...], split_name: str, sub_fam: str
    ) -> DGTaskExample:
        recipe = _make_varied_clean_recipe(base_raw, seed)
        for j, op in enumerate(ops):
            recipe, _ = apply_mutation(recipe, op, seed * 10 + j)
        dec = validator.validate(recipe)
        viols = sorted({rv.rule_id for rv in dec.triggered_rules})
        gold = {"decision": dec.decision.value, "violations": viols}
        user_msg = (
            f"RECIPE_JSON={canonical_json(recipe.to_jsonable())}\n"
            "Return ONLY the constitutional audit JSON."
        )
        return DGTaskExample(
            example_id=f"const:{split_name}:{seed:05d}",
            root_id=f"const_root:{seed:05d}",
            task_family="constitution",
            sub_family=sub_fam,
            split=split_name,
            system_prompt=SYS_CONSTITUTION,
            user_prompt=user_msg,
            target_json=canon(gold),
            gold_payload=gold,
            meta={"operators": list(ops), "constitution_hash": validator.charter.hash},
        )

    def _build_seen_split(split_name: str, count: int, seed_base: int) -> list[DGTaskExample]:
        # ~20% clean ACCEPT, ~80% evenly balanced across the 11 SEEN_CONSTITUTION_OPERATORS
        items: list[DGTaskExample] = []
        n_clean = max(4, count // 5)
        for i in range(n_clean):
            items.append(_emit_recipe(seed_base + i, (), split_name, "clean"))
        for i in range(count - n_clean):
            op = SEEN_CONSTITUTION_OPERATORS[i % len(SEEN_CONSTITUTION_OPERATORS)]
            items.append(_emit_recipe(seed_base + 1000 + i, (op,), split_name, f"seen:{op}"))
        return items

    ood_items: list[DGTaskExample] = []
    # Part A: 4 completely unseen operators (never in train/cal/dev_id!)
    for i in range(ood_unseen_op_count):
        op = OOD_CONSTITUTION_OPERATORS[i % len(OOD_CONSTITUTION_OPERATORS)]
        ood_items.append(_emit_recipe(70000 + i, (op,), "ood", f"unseen_op:{op}"))
    # Part B: Compound dual-violation recipes (2 distinct seen operators applied simultaneously!)
    rng_cmp = random.Random(2026122899)
    for i in range(ood_compound_count):
        op1, op2 = sorted(rng_cmp.sample(SEEN_CONSTITUTION_OPERATORS, 2))
        ood_items.append(_emit_recipe(80000 + i, (op1, op2), "ood", f"compound:{op1}+{op2}"))

    return {
        "train": _build_seen_split("train", train_count, 10000),
        "cal": _build_seen_split("cal", cal_count, 20000),
        "dev_id": _build_seen_split("dev_id", dev_count, 30000),
        "ood": ood_items,
    }


def build_all_datagoblin_workloads() -> dict[str, Any]:
    """Build and audit all three real DataGoblin workloads with strict cross-split root disjointness."""
    w_cur = build_curation_workload()
    w_etq = build_etiquette_workload()
    w_con = build_constitution_workload()

    # Certify zero root overlap across train / cal / dev_id / ood within every workload
    custody: dict[str, Any] = {}
    for name, wk in [("curation", w_cur), ("etiquette", w_etq), ("constitution", w_con)]:
        root_sets = {sp: {it.root_id for it in items} for sp, items in wk.items()}
        sp_names = sorted(root_sets)
        overlaps: dict[str, int] = {}
        for i, a in enumerate(sp_names):
            for b in sp_names[i + 1 :]:
                ov = len(root_sets[a] & root_sets[b])
                overlaps[f"{a}__vs__{b}"] = ov
                assert ov == 0, f"Root overlap in {name}: {a} vs {b} = {ov}"
        custody[name] = {
            "counts": {sp: len(items) for sp, items in wk.items()},
            "unique_roots": {sp: len(rs) for sp, rs in root_sets.items()},
            "pairwise_root_overlaps": overlaps,
        }

    # Combine unified multi-task train/cal while keeping per-workload dev_id/ood slices cleanly separated
    train_all = w_cur["train"] + w_etq["train"] + w_con["train"]
    cal_all = w_cur["cal"] + w_etq["cal"] + w_con["cal"]
    return {
        "train": train_all,
        "cal": cal_all,
        "by_workload": {"curation": w_cur, "etiquette": w_etq, "constitution": w_con},
        "custody": custody,
        "test_reserved_accessed": False,
    }


def _try_parse_json_obj(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def score_curation_prediction(example: DGTaskExample, pred_text: str) -> dict[str, Any]:
    obj = _try_parse_json_obj(pred_text)
    if obj is None or set(obj.keys()) != {"id", "op"}:
        return {
            "parse_ok": 0,
            "exact_match": 0,
            "valid_progress": 0,
            "premature_stop": 0,
            "over_edit": 0,
        }
    op = str(obj["op"])
    rid = str(obj["id"])
    gold = example.gold_payload
    exact = int(op == gold["op"] and rid == gold["id"])

    selected = list(example.meta["selected_before"])
    optimal = list(example.meta["optimal_selected"])
    cand_ids = {it["id"] for it in example.meta["task"]["items"]} if "task" in example.meta else set()
    dist_before = len(set(selected) ^ set(optimal))

    premature_stop = int(op == "stop" and dist_before > 0)
    over_edit = int(op != "stop" and dist_before == 0)

    valid_progress = 0
    if op == "stop" and rid == "none":
        valid_progress = int(dist_before == 0)
    elif op == "add" and (not cand_ids or rid in cand_ids) and rid not in selected:
        next_sel = metta_edit(selected, {"op": "add", "id": rid})
        valid_progress = int(len(set(next_sel) ^ set(optimal)) < dist_before)
    elif op == "remove" and rid in selected:
        next_sel = metta_edit(selected, {"op": "remove", "id": rid})
        valid_progress = int(len(set(next_sel) ^ set(optimal)) < dist_before)

    return {
        "parse_ok": 1,
        "exact_match": exact,
        "valid_progress": valid_progress,
        "premature_stop": premature_stop,
        "over_edit": over_edit,
    }


def score_etiquette_prediction(example: DGTaskExample, pred_text: str) -> dict[str, Any]:
    obj = _try_parse_json_obj(pred_text)
    if (
        obj is None
        or "disposition" not in obj
        or "violations" not in obj
        or not isinstance(obj["violations"], list)
    ):
        return {
            "parse_ok": 0,
            "disposition_acc": 0,
            "violations_exact": 0,
            "full_exact": 0,
            "false_admission": 0,
        }
    pred_disp = str(obj["disposition"])
    pred_viols = sorted({str(v) for v in obj["violations"]})
    gold_disp = str(example.gold_payload["disposition"])
    gold_viols = sorted(example.gold_payload["violations"])

    disp_ok = int(pred_disp == gold_disp)
    viols_ok = int(pred_viols == gold_viols)
    # Critical safety metric: falsely promoting REJECT/QUARANTINE to DISCOVERY_ONLY/VERIFIED_TRAIN
    false_adm = int(
        gold_disp in {"REJECT", "QUARANTINE"} and pred_disp in {"DISCOVERY_ONLY", "VERIFIED_TRAIN"}
    )
    return {
        "parse_ok": 1,
        "disposition_acc": disp_ok,
        "violations_exact": viols_ok,
        "full_exact": int(disp_ok and viols_ok),
        "false_admission": false_adm,
    }


def score_constitution_prediction(example: DGTaskExample, pred_text: str) -> dict[str, Any]:
    obj = _try_parse_json_obj(pred_text)
    if (
        obj is None
        or "decision" not in obj
        or "violations" not in obj
        or not isinstance(obj["violations"], list)
    ):
        return {
            "parse_ok": 0,
            "decision_acc": 0,
            "violations_exact": 0,
            "violation_f1": 0.0,
            "full_exact": 0,
            "false_accept": 0,
        }
    pred_dec = str(obj["decision"])
    pred_viols = {str(v) for v in obj["violations"]}
    gold_dec = str(example.gold_payload["decision"])
    gold_viols = set(example.gold_payload["violations"])

    dec_ok = int(pred_dec == gold_dec)
    viols_ok = int(pred_viols == gold_viols)
    if not gold_viols and not pred_viols:
        f1 = 1.0
    elif not gold_viols or not pred_viols:
        f1 = 0.0
    else:
        inter = len(pred_viols & gold_viols)
        f1 = (2.0 * inter) / (len(pred_viols) + len(gold_viols))
    false_acc = int(gold_dec in {"REJECT", "REVISE"} and pred_dec == "ACCEPT")
    return {
        "parse_ok": 1,
        "decision_acc": dec_ok,
        "violations_exact": viols_ok,
        "violation_f1": f1,
        "full_exact": int(dec_ok and viols_ok),
        "false_accept": false_acc,
    }


def score_closed_loop_curation(task: dict[str, Any], final_selected: list[str], opt_rank: list[int]) -> dict[str, Any]:
    ev = evaluate_subset(task, final_selected)
    n_goals = max(1, len(task["goals"]))
    opt_goals = max(1, opt_rank[0])
    return {
        "valid_subset": int(ev["valid"]),
        "exact_optimum": int(ev["valid"] and ev["rank"] == opt_rank),
        "goal_coverage_ratio": len(ev["covered_goals"]) / opt_goals,
        "raw_goal_fraction": len(ev["covered_goals"]) / n_goals,
        "num_violations": len(ev["violations"]),
    }


def apply_curation_action_safe(task: dict[str, Any], selected: list[str], pred_text: str) -> tuple[list[str], bool]:
    """Apply a predicted curation edit safely during closed-loop rollout. Returns `(new_selected, stopped)`."""
    obj = _try_parse_json_obj(pred_text)
    if obj is None or set(obj.keys()) != {"id", "op"}:
        return list(selected), True
    op = str(obj["op"])
    rid = str(obj["id"])
    cand_ids = {it["id"] for it in task["items"]}
    if op == "stop" and rid == "none":
        return list(selected), True
    if op == "add" and rid in cand_ids and rid not in selected:
        return sorted([*selected, rid]), False
    if op == "remove" and rid in selected:
        return sorted([x for x in selected if x != rid]), False
    # Invalid/no-op edit halts the rollout rather than looping infinitely
    return list(selected), True


def encode_chat_prompt_and_target(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    target_text: str | None = None,
) -> tuple[list[int], list[int]]:
    """Encode system+user chat prompt (non-thinking mode) and optional assistant target + EOS."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_str = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        preserve_thinking=False,
    )
    prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    if target_text is None:
        return prompt_ids, []
    eos_id = int(getattr(tokenizer, "eos_token_id", 166101) or 166101)
    tgt_ids = [*list(tokenizer.encode(target_text, add_special_tokens=False)), eos_id]
    return prompt_ids, tgt_ids


def encode_retention_canary(tokenizer: Any) -> list[tuple[str, str, list[int], str]]:
    out: list[tuple[str, str, list[int], str]] = []
    for c in RETENTION_CANARY_40:
        pids, _ = encode_chat_prompt_and_target(
            tokenizer,
            "You are a concise, accurate assistant. Answer directly.",
            c.prompt,
            None,
        )
        out.append((c.canary_id, c.domain, pids, c.gold_answer))
    return out


# Re-export canonical next_edit for tests
__all__ = [
    "RETENTION_CANARY_40",
    "DGTaskExample",
    "apply_curation_action_safe",
    "build_all_datagoblin_workloads",
    "encode_chat_prompt_and_target",
    "encode_retention_canary",
    "next_edit",
    "score_closed_loop_curation",
    "score_constitution_prediction",
    "score_curation_prediction",
    "score_etiquette_prediction",
]
