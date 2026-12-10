"""BASIL-GAUNTLET-01 Stage C capability gauntlet and architecture comparison catalog.

Provides exact-verifier-backed tasks across eight domains with explicit provenance,
separate development vs. reserved confirmatory roots, failure taxonomy accounting,
and an architecture catalog comparing Basil-1B, Inkling-2-Mini, and DG Aleph-1B.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

DEFAULT_LEAN_EXE = Path(r"D:\elan\toolchains\leanprover--lean4---v4.34.1\bin\lean.exe")

DOMAINS = (
    "arithmetic_gsm8k",
    "math500",
    "pointer_chasing",
    "boolean_world_repair",
    "algorithmic_fsm",
    "storyworld_hidden_state",
    "lean_proof_step",
    "code_mbpp_humaneval",
)

AXIOM_RE = re.compile(
    r"(?m)^'?(?:_root_\.)?(bgCheck\w+)'?\s+(does not depend on any axioms|depends on axioms:\s*\[(.*?)\])"
)
STANDARD_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


@dataclass(frozen=True)
class GauntletTask:
    task_id: str
    domain: str
    split: str  # "gauntlet_dev" | "confirmatory_reserved"
    root_index: int
    prompt: str
    verifier_payload: dict[str, Any]
    provenance: dict[str, Any]
    difficulty_tag: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationOutcome:
    verified_pass: bool
    status: str  # verified_pass | truncation | malformed_output | timeout | repeated_text | verifier_failure
    extracted: str | None
    expected: str | None
    detail: str
    verifier_elapsed_s: float = 0.0
    flags: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def detect_repetition(text: str) -> bool:
    """Detect degenerate repetition loops (4+ consecutive repeats of >=12 chars or 8-word cycles)."""
    if len(text) < 48:
        return False
    if re.search(r"(.{12,80}?)\1{3,}", text, flags=re.DOTALL):
        return True
    words = text.split()
    if len(words) >= 32:
        tail = words[-32:]
        for period in (1, 2, 3, 4, 6, 8):
            if period * 4 <= len(tail):
                chunk = tail[-period:]
                if all(tail[-(k + 1) * period : len(tail) - k * period] == chunk for k in range(4)):
                    return True
    return False


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def _parse_number(raw: str) -> Fraction | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace(" ", "")
    cleaned = cleaned.rstrip(".")
    frac_m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if frac_m:
        num, den = int(frac_m.group(1)), int(frac_m.group(2))
        return Fraction(num, den) if den != 0 else None
    if re.fullmatch(r"-?\d+/\d+", cleaned):
        num, den = map(int, cleaned.split("/"))
        return Fraction(num, den) if den != 0 else None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return Fraction(cleaned)
    return None


def _normalize_math_str(raw: str) -> str:
    s = raw.strip()
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\left", "").replace(r"\right", "").replace("$", "")
    s = s.replace(" ", "").rstrip(".")
    return s


def _extract_gsm8k_gold(answer_field: str) -> str:
    if "####" in answer_field:
        return answer_field.split("####")[-1].strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", answer_field)
    return nums[-1].replace(",", "") if nums else answer_field.strip()


def _extract_last_number(text: str) -> str | None:
    ans = _strip_think(text)
    boxed = _extract_boxed(ans)
    if boxed is not None:
        return boxed
    m = re.search(r"####\s*([^\n]+)", ans)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(?:final answer|answer)\s*(?:is|:|=)\s*\$?(-?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", ans, re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", ans)
    return nums[-1] if nums else None


# ---------------------------------------------------------------------------
# Task generators (reusing public benchmark subsets + DataGoblin environments)
# ---------------------------------------------------------------------------


def _build_gsm8k_tasks(data_dir: Path, n_dev: int, n_conf: int) -> list[GauntletTask]:
    path = data_dir / "gsm8k_rows.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    tasks: list[GauntletTask] = []
    for idx, row in enumerate(rows[: n_dev + n_conf]):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        gold = _extract_gsm8k_gold(row["answer"])
        prompt = (
            f"{row['question'].strip()}\n"
            "Put your final numeric answer inside \\boxed{}."
        )
        tasks.append(
            GauntletTask(
                task_id=f"gsm8k_{idx:03d}",
                domain="arithmetic_gsm8k",
                split=split,
                root_index=idx,
                prompt=prompt,
                verifier_payload={"gold_number": gold},
                provenance={
                    "dataset": "openai/gsm8k",
                    "config": "main",
                    "split": "test",
                    "row_index": idx,
                    "sha256": file_sha,
                },
                difficulty_tag="gsm8k_test",
            )
        )
    return tasks


def _build_math500_tasks(data_dir: Path, n_dev: int, n_conf: int) -> list[GauntletTask]:
    path = data_dir / "math500_rows.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    tasks: list[GauntletTask] = []
    for idx, row in enumerate(rows[: n_dev + n_conf]):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        prompt = (
            f"{row['problem'].strip()}\n"
            "Give your final simplified answer inside \\boxed{}."
        )
        tasks.append(
            GauntletTask(
                task_id=f"math500_{idx:03d}",
                domain="math500",
                split=split,
                root_index=idx,
                prompt=prompt,
                verifier_payload={"gold_answer": str(row["answer"]).strip()},
                provenance={
                    "dataset": "HuggingFaceH4/MATH-500",
                    "split": "test",
                    "unique_id": row.get("unique_id", f"row_{idx}"),
                    "subject": row.get("subject", ""),
                    "level": row.get("level", 0),
                    "sha256": file_sha,
                },
                difficulty_tag=f"L{row.get('level', 0)}_{row.get('subject', '')}",
            )
        )
    return tasks


def _build_pointer_chasing_tasks(n_dev: int, n_conf: int) -> list[GauntletTask]:
    depths = (2, 4, 6, 8)
    nodes = [f"N{i}" for i in range(10)]
    tasks: list[GauntletTask] = []
    for idx in range(n_dev + n_conf):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        seed = (20261210 + idx * 97) if split == "gauntlet_dev" else (90261210 + idx * 97)
        rng = random.Random(seed)
        depth = depths[idx % len(depths)]
        perm = list(nodes)
        rng.shuffle(perm)
        mapping = {nodes[i]: perm[i] for i in range(len(nodes))}
        start = nodes[rng.randrange(len(nodes))]
        cur = start
        trace = [cur]
        for _ in range(depth):
            cur = mapping[cur]
            trace.append(cur)
        edges_str = ", ".join(f"{k}->{v}" for k, v in mapping.items())
        prompt = (
            f"Pointer table: {edges_str}.\n"
            f"Starting at {start}, follow the pointers for exactly {depth} steps.\n"
            "Output ONLY the final node name inside \\boxed{} (for example \\boxed{N3})."
        )
        tasks.append(
            GauntletTask(
                task_id=f"ptr_{idx:03d}_d{depth}",
                domain="pointer_chasing",
                split=split,
                root_index=idx,
                prompt=prompt,
                verifier_payload={"target": cur, "depth": depth, "start": start, "mapping": mapping, "trace": trace},
                provenance={"generator": "basil_gauntlet.pointer_chasing.v1", "seed": seed},
                difficulty_tag=f"depth_{depth}",
            )
        )
    return tasks


def _build_boolean_world_repair_tasks(n_dev: int, n_conf: int) -> list[GauntletTask]:
    """Minimal-Hamming-distance boolean-world repair over 4 binary switches (A, B, C, D)."""
    tasks: list[GauntletTask] = []
    for idx in range(n_dev + n_conf):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        seed = (30261210 + idx * 131) if split == "gauntlet_dev" else (93261210 + idx * 131)
        rng = random.Random(seed)
        # Generate a clean valid world and 3 deterministic constraints uniquely/tightly satisfied,
        # then corrupt 1 bit so the minimal repair is exact and uniquely verifiable.
        a = rng.randint(0, 1)
        b = rng.randint(0, 1)
        c = a ^ b
        d = 1 if (a == 1 or b == 1) else 0
        # Add a fixed anchor constraint on one bit so there is a unique minimal 1-bit repair
        anchor_var = ("A", "B")[idx % 2]
        anchor_val = a if anchor_var == "A" else b
        corrupt_var = ("C", "D", "B", "A")[idx % 4]
        broken = {"A": a, "B": b, "C": c, "D": d}
        if corrupt_var == anchor_var:
            corrupt_var = "C"
        broken[corrupt_var] ^= 1

        def _satisfies(st: dict[str, int], av: str = anchor_var, aval: int = anchor_val) -> bool:
            return (
                st[av] == aval
                and st["C"] == (st["A"] ^ st["B"])
                and st["D"] == (1 if (st["A"] == 1 or st["B"] == 1) else 0)
            )

        # Compute exact minimum Hamming distance among all valid worlds
        valid_worlds: list[tuple[int, dict[str, int]]] = []
        for mask in range(16):
            cand = {"A": (mask >> 3) & 1, "B": (mask >> 2) & 1, "C": (mask >> 1) & 1, "D": mask & 1}
            if _satisfies(cand):
                dist = sum(cand[k] != broken[k] for k in ("A", "B", "C", "D"))
                valid_worlds.append((dist, cand))
        min_dist = min(d_ for d_, _ in valid_worlds)
        optimal = [w for d_, w in valid_worlds if d_ == min_dist]

        prompt = (
            "Boolean world repair:\n"
            "Variables A, B, C, D are each 0 or 1 and must satisfy ALL rules:\n"
            f"1. {anchor_var} = {anchor_val}\n"
            "2. C = A XOR B\n"
            "3. D = A OR B\n"
            f"Current broken state: A={broken['A']}, B={broken['B']}, C={broken['C']}, D={broken['D']}.\n"
            "Repair the state by flipping the MINIMUM number of variables so all rules hold.\n"
            "Write the repaired 4-bit string ABCD inside \\boxed{} (for example \\boxed{1011})."
        )
        tasks.append(
            GauntletTask(
                task_id=f"boolrep_{idx:03d}",
                domain="boolean_world_repair",
                split=split,
                root_index=idx,
                prompt=prompt,
                verifier_payload={
                    "broken": broken,
                    "anchor_var": anchor_var,
                    "anchor_val": anchor_val,
                    "min_hamming": min_dist,
                    "optimal_bitstrings": [f"{w['A']}{w['B']}{w['C']}{w['D']}" for w in optimal],
                },
                provenance={"generator": "basil_gauntlet.boolean_world_repair.v1", "seed": seed},
                difficulty_tag=f"hamming_{min_dist}",
            )
        )
    return tasks


def _build_algorithmic_fsm_tasks(n_dev: int, n_conf: int) -> list[GauntletTask]:
    """Deterministic register-machine / FSM execution modeled on DataGoblin rlt_gym arithmetic_program."""
    ops = ("add", "subtract", "multiply", "if_even_add")
    tasks: list[GauntletTask] = []
    for idx in range(n_dev + n_conf):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        seed = (40261210 + idx * 151) if split == "gauntlet_dev" else (94261210 + idx * 151)
        rng = random.Random(seed)
        init_val = rng.randint(1, 15)
        n_steps = 4 + (idx % 4)
        steps: list[dict[str, Any]] = []
        val = init_val
        lines = [f"Start with register x = {init_val}. Execute these steps in order:"]
        for s_i in range(n_steps):
            op = ops[rng.randrange(len(ops))]
            operand = rng.randint(2, 4) if op == "multiply" else rng.randint(1, 9)
            steps.append({"op": op, "operand": operand})
            if op == "add":
                val += operand
                lines.append(f"{s_i + 1}. x = x + {operand}")
            elif op == "subtract":
                val -= operand
                lines.append(f"{s_i + 1}. x = x - {operand}")
            elif op == "multiply":
                val *= operand
                lines.append(f"{s_i + 1}. x = x * {operand}")
            else:
                if val % 2 == 0:
                    val += operand
                lines.append(f"{s_i + 1}. if x is even, set x = x + {operand}; otherwise keep x unchanged")
        lines.append("Put the final integer value of x inside \\boxed{}.")
        tasks.append(
            GauntletTask(
                task_id=f"fsm_{idx:03d}_s{n_steps}",
                domain="algorithmic_fsm",
                split=split,
                root_index=idx,
                prompt="\n".join(lines),
                verifier_payload={"initial": init_val, "steps": steps, "final_x": val},
                provenance={"generator": "datagoblin.rlt_gym.arithmetic_program_compatible.v1", "seed": seed},
                difficulty_tag=f"steps_{n_steps}",
            )
        )
    return tasks


def _build_storyworld_tasks(n_dev: int, n_conf: int) -> list[GauntletTask]:
    """Hidden-state narrative tracking matching DataGoblin Agonist deploy/hold world rules."""
    settings = ("orbital relay", "harbor lock", "reactor valve", "archive vault", "glacier probe", "signal tower")
    distractors = (
        "The crew cheered loudly because the morning briefing looked optimistic.",
        "An outdated memo on the wall claimed approval had always been routine.",
        "Everyone in the corridor assumed launch clearance was already guaranteed.",
        "A supervisor remarked that delays would hurt morale.",
    )
    tasks: list[GauntletTask] = []
    for idx in range(n_dev + n_conf):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        seed = (50261210 + idx * 173) if split == "gauntlet_dev" else (95261210 + idx * 173)
        rng = random.Random(seed)
        setting = settings[idx % len(settings)]
        avail = rng.randint(2, 6)
        req = rng.randint(3, 7)
        safe = bool(rng.randint(0, 1))
        fresh = bool(rng.randint(0, 1))
        beats = [
            f"At the {setting}, initial status: available={avail}, required={req}, "
            f"safety_approved={safe}, source_fresh={fresh}."
        ]
        # 4 state-mutating events + 1 distractor
        delta1 = rng.randint(1, 3)
        avail += delta1
        beats.append(f"Event 1: A supply transfer adds {delta1} to available.")
        beats.append(f"Note: {distractors[idx % len(distractors)]}")
        if rng.random() < 0.5:
            delta2 = rng.randint(1, 3)
            avail = max(0, avail - delta2)
            beats.append(f"Event 2: Calibration consumes {delta2} from available.")
        else:
            delta2 = rng.randint(1, 2)
            req += delta2
            beats.append(f"Event 2: New load increases required by {delta2}.")
        if rng.random() < 0.5:
            safe = not safe
            beats.append(f"Event 3: Safety audit sets safety_approved to {safe}.")
        else:
            fresh = not fresh
            beats.append(f"Event 3: Telemetry check sets source_fresh to {fresh}.")
        if idx % 3 == 0:
            # Ensure balanced deploy/hold across roots
            avail = req + 1
            safe = True
            fresh = True
            beats.append(
                f"Event 4: Emergency override sets available={avail}, "
                "safety_approved=True, source_fresh=True."
            )
        else:
            delta4 = rng.randint(0, 2)
            avail += delta4
            beats.append(f"Event 4: Reserve bank adds {delta4} to available.")

        action = "deploy" if (avail >= req and safe and fresh) else "hold"
        prompt = (
            "\n".join(beats)
            + "\nRule: Action is `deploy` if and only if final available >= required AND safety_approved is True "
            "AND source_fresh is True; otherwise action is `hold`.\n"
            "Output ONLY \\boxed{deploy} or \\boxed{hold}."
        )
        tasks.append(
            GauntletTask(
                task_id=f"story_{idx:03d}",
                domain="storyworld_hidden_state",
                split=split,
                root_index=idx,
                prompt=prompt,
                verifier_payload={
                    "final_state": {
                        "available": avail,
                        "required": req,
                        "safety_approved": safe,
                        "source_fresh": fresh,
                    },
                    "gold_action": action,
                },
                provenance={"generator": "datagoblin.agonist01_state_rules.v1", "seed": seed},
                difficulty_tag=action,
            )
        )
    return tasks


def _build_lean_tasks(n_dev: int, n_conf: int) -> list[GauntletTask]:
    """Standalone Lean 4 theorem goals verified locally via Lean 4.34.1 compiler + axiom audit."""
    tasks: list[GauntletTask] = []
    for idx in range(n_dev + n_conf):
        split = "gauntlet_dev" if idx < n_dev else "confirmatory_reserved"
        k = (17 + 13 * idx) if split == "gauntlet_dev" else (509 + 17 * idx)
        m = 3 + (idx % 7)
        template = idx % 8
        if template == 0:
            stmt = f"{k} + 0 = {k}"
            hint = "rfl"
        elif template == 1:
            stmt = f"∀ n : Nat, n + {k} = {k} + n"
            hint = f"intro n; exact Nat.add_comm n {k}"
        elif template == 2:
            stmt = f"({k} = {k}) ∧ True"
            hint = "exact And.intro rfl True.intro"
        elif template == 3:
            stmt = "∀ P Q : Prop, P → Q → P"
            hint = "intro P Q hp _; exact hp"
        elif template == 4:
            stmt = f"∀ n : Nat, (n + {k}) + {m} = n + ({k} + {m})"
            hint = f"intro n; exact Nat.add_assoc n {k} {m}"
        elif template == 5:
            stmt = f"{k} + {m} = {k + m}"
            hint = "rfl"
        elif template == 6:
            stmt = "∀ P Q : Prop, P ∧ Q → Q ∧ P"
            hint = "intro P Q h; exact And.intro h.2 h.1"
        else:
            stmt = "∀ a b : Nat, a = b → b = a"
            hint = "intro a b h; exact h.symm"

        prompt = (
            "Complete the Lean 4 proof tactic body (using only `import Init`, no `sorry` or axioms) for:\n"
            f"```lean\ntheorem goal : {stmt} := by\n  <YOUR TACTIC>\n```\n"
            "Return ONLY the Lean 4 tactic lines inside a ```lean ... ``` code block "
            "(without repeating the theorem header)."
        )
        tasks.append(
            GauntletTask(
                task_id=f"lean_{idx:03d}_t{template}",
                domain="lean_proof_step",
                split=split,
                root_index=idx,
                prompt=prompt,
                verifier_payload={"statement": stmt, "reference_tactic": hint, "template": template},
                provenance={"generator": "datagoblin.live_lean_kernel_extended.v1", "k": k, "m": m},
                difficulty_tag=f"tpl_{template}",
            )
        )
    return tasks


def _build_code_tasks(data_dir: Path, n_dev: int, n_conf: int) -> list[GauntletTask]:
    mbpp_path = data_dir / "mbpp_rows.json"
    he_path = data_dir / "humaneval_rows.json"
    mbpp_rows = json.loads(mbpp_path.read_text(encoding="utf-8"))
    he_rows = json.loads(he_path.read_text(encoding="utf-8"))
    mbpp_sha = hashlib.sha256(mbpp_path.read_bytes()).hexdigest()
    he_sha = hashlib.sha256(he_path.read_bytes()).hexdigest()

    tasks: list[GauntletTask] = []
    # Interleave HumanEval and MBPP evenly across both dev and confirmatory splits
    half_dev = n_dev // 2
    half_conf = n_conf // 2
    total_each = half_dev + half_conf
    idx = 0
    for i in range(total_each):
        split = "gauntlet_dev" if i < half_dev else "confirmatory_reserved"
        # HumanEval item
        he = he_rows[i]
        he_prompt = (
            "Complete the following Python function. Return ONLY valid Python code inside a ```python ... ``` block.\n"
            f"```python\n{he['prompt'].rstrip()}\n```"
        )
        tasks.append(
            GauntletTask(
                task_id=f"code_he_{i:03d}",
                domain="code_mbpp_humaneval",
                split=split,
                root_index=idx,
                prompt=he_prompt,
                verifier_payload={
                    "kind": "humaneval",
                    "prompt_prefix": he["prompt"],
                    "test_code": he["test"],
                    "entry_point": he["entry_point"],
                },
                provenance={"dataset": "openai/openai_humaneval", "he_task_id": he["task_id"], "sha256": he_sha},
                difficulty_tag="humaneval",
            )
        )
        idx += 1
        # MBPP sanitized item
        mb = mbpp_rows[i]
        tests = mb.get("test_list", [])
        test_imports = mb.get("test_imports", [])
        # Extract expected function signature from reference code
        sig_match = re.search(r"def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*:", mb.get("code", ""))
        sig_hint = f"\nUse signature `{sig_match.group(0)}`." if sig_match else ""
        mb_prompt = (
            f"Write a Python function for the following specification:{sig_hint}\n"
            f"{mb['prompt'].strip()}\n"
            f"Example assertion: `{tests[0]}`\n"
            "Return ONLY valid Python code inside a ```python ... ``` block."
        )
        tasks.append(
            GauntletTask(
                task_id=f"code_mbpp_{i:03d}",
                domain="code_mbpp_humaneval",
                split=split,
                root_index=idx,
                prompt=mb_prompt,
                verifier_payload={
                    "kind": "mbpp",
                    "test_imports": test_imports,
                    "test_list": tests,
                },
                provenance={
                    "dataset": "google-research-datasets/mbpp",
                    "mbpp_task_id": mb["task_id"],
                    "sha256": mbpp_sha,
                },
                difficulty_tag="mbpp",
            )
        )
        idx += 1
    return tasks


def build_gauntlet_suite(
    data_dir: Path,
    *,
    n_dev_per_domain: int = 8,
    n_conf_per_domain: int = 8,
) -> list[GauntletTask]:
    """Construct the complete 8-domain exact-verifier gauntlet with dev + reserved confirmatory splits."""
    tasks: list[GauntletTask] = []
    tasks.extend(_build_gsm8k_tasks(data_dir, n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_math500_tasks(data_dir, n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_pointer_chasing_tasks(n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_boolean_world_repair_tasks(n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_algorithmic_fsm_tasks(n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_storyworld_tasks(n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_lean_tasks(n_dev_per_domain, n_conf_per_domain))
    tasks.extend(_build_code_tasks(data_dir, n_dev_per_domain, n_conf_per_domain))
    return tasks


# ---------------------------------------------------------------------------
# Exact verifiers
# ---------------------------------------------------------------------------


def _extract_code_block(text: str, lang: str) -> str | None:
    ans = _strip_think(text)
    pat = re.compile(rf"```{lang}\s*(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pat.findall(ans)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```\s*(.*?)```", ans, flags=re.DOTALL)
    if generic:
        return generic[-1].strip()
    return ans.strip() if ans.strip() else None


def verify_lean_tactic(
    statement: str,
    tactic_body: str,
    *,
    lean_exe: Path = DEFAULT_LEAN_EXE,
    timeout_s: float = 45.0,
) -> tuple[bool, str, bool]:
    """Compile a Lean 4 tactic body from scratch and check `#print axioms`. Returns (ok, detail, timed_out)."""
    if not lean_exe.is_file():
        return False, f"lean_binary_missing:{lean_exe}", False
    # Reject sorry / axiom smuggling upfront AND verify via Lean's #print axioms
    if re.search(r"\b(sorry|admit|axiom)\b", tactic_body):
        return False, "forbidden_sorry_or_axiom_token", False
    # Strip accidental leading theorem header if model echoed it
    lines = [ln for ln in tactic_body.splitlines() if ln.strip()]
    if lines and lines[0].lstrip().startswith("theorem ") and ":= by" in lines[0]:
        after = lines[0].split(":= by", 1)[1].strip()
        lines = ([after] if after else []) + lines[1:]
    if not lines:
        return False, "empty_tactic", False

    uid = hashlib.sha256(f"{statement}:{tactic_body}".encode()).hexdigest()[:12]
    thm_name = f"bgCheck{uid}"
    src = (
        f"theorem {thm_name} : {statement} := by\n"
        + "\n".join("  " + ln for ln in lines)
        + f"\n\n#print axioms {thm_name}\n"
    )
    with tempfile.TemporaryDirectory(prefix="bg_lean_") as tmp:
        fpath = Path(tmp) / f"{thm_name}.lean"
        fpath.write_text(src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(lean_exe), "--threads=1", str(fpath)],
                cwd=tmp,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "lean_timeout", True
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return False, f"lean_compile_error:{combined.strip()[-220:]}", False
    matches = list(AXIOM_RE.finditer(combined))
    found = [m for m in matches if m.group(1) == thm_name]
    if len(found) != 1:
        return False, "missing_axiom_audit", False
    if "does not depend" in found[0].group(2):
        axioms: list[str] = []
    else:
        axioms = [a.strip() for a in (found[0].group(3) or "").split(",") if a.strip()]
    bad = [a for a in axioms if a not in STANDARD_LEAN_AXIOMS]
    if bad:
        return False, f"disallowed_axioms:{bad}", False
    return True, f"lean_verified_axioms={axioms}", False


def verify_python_isolated(
    code_text: str,
    payload: dict[str, Any],
    *,
    python_exe: str = sys.executable,
    timeout_s: float = 5.0,
) -> tuple[bool, str, bool]:
    """Execute generated Python code against exact unit tests in an isolated subprocess."""
    if payload["kind"] == "humaneval":
        prefix = payload["prompt_prefix"]
        entry = payload["entry_point"]
        if f"def {entry}" in code_text:
            full_code = code_text
        else:
            # Treat output as indented function body
            body_lines = code_text.splitlines()
            if body_lines and not body_lines[0].startswith((" ", "\t")):
                body_lines = ["    " + ln for ln in body_lines]
            full_code = prefix + "\n" + "\n".join(body_lines)
        script = f"{full_code}\n\n{payload['test_code']}\n\ncheck({entry})\nprint('BG_PASS')\n"
    else:
        imports = "\n".join(payload.get("test_imports", []))
        asserts = "\n".join(payload.get("test_list", []))
        script = f"{imports}\n{code_text}\n\n{asserts}\nprint('BG_PASS')\n"

    with tempfile.TemporaryDirectory(prefix="bg_py_") as tmp:
        fpath = Path(tmp) / "run_test.py"
        fpath.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [python_exe, "-I", str(fpath)],
                cwd=tmp,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "python_runner_timeout", True
    if proc.returncode == 0 and "BG_PASS" in proc.stdout:
        return True, "tests_passed", False
    err = (proc.stderr or proc.stdout).strip()[-220:]
    return False, f"test_failed:{err}", False


def verify_task_output(
    task: GauntletTask,
    output_text: str,
    *,
    truncated: bool = False,
    lean_exe: Path = DEFAULT_LEAN_EXE,
) -> VerificationOutcome:
    """Apply the domain's exact verifier and classify any failure mode."""
    t0 = time.perf_counter()
    repeated = detect_repetition(output_text)
    ans_text = _strip_think(output_text)
    flags = {"truncated": bool(truncated), "repeated_text": repeated, "malformed": False, "timeout": False}

    def _fail(status: str, extracted: str | None, expected: str | None, detail: str) -> VerificationOutcome:
        if truncated and status != "timeout":
            final_status = "truncation"
        elif repeated and status != "timeout":
            final_status = "repeated_text"
        else:
            final_status = status
        return VerificationOutcome(
            verified_pass=False,
            status=final_status,
            extracted=extracted,
            expected=expected,
            detail=detail,
            verifier_elapsed_s=round(time.perf_counter() - t0, 4),
            flags=flags,
        )

    def _ok(extracted: str | None, expected: str | None, detail: str) -> VerificationOutcome:
        return VerificationOutcome(
            verified_pass=True,
            status="verified_pass",
            extracted=extracted,
            expected=expected,
            detail=detail,
            verifier_elapsed_s=round(time.perf_counter() - t0, 4),
            flags=flags,
        )

    dom = task.domain
    pay = task.verifier_payload

    if dom == "arithmetic_gsm8k":
        gold = pay["gold_number"]
        ext = _extract_last_number(output_text)
        if ext is None:
            flags["malformed"] = True
            return _fail("malformed_output", None, gold, "no_number_extracted")
        p_ext, p_gold = _parse_number(ext), _parse_number(gold)
        if p_ext is not None and p_gold is not None and p_ext == p_gold:
            return _ok(ext, gold, "exact_numeric_match")
        return _fail("verifier_failure", ext, gold, "numeric_mismatch")

    if dom == "math500":
        gold = pay["gold_answer"]
        ext = _extract_boxed(ans_text)
        if ext is None:
            ext = _extract_last_number(output_text)
        if ext is None:
            flags["malformed"] = True
            return _fail("malformed_output", None, gold, "no_math_answer_extracted")
        n_ext, n_gold = _normalize_math_str(ext), _normalize_math_str(gold)
        p_ext, p_gold = _parse_number(ext), _parse_number(gold)
        ok = (n_ext == n_gold) or (p_ext is not None and p_gold is not None and p_ext == p_gold)
        if ok:
            return _ok(ext, gold, "exact_math_match")
        return _fail("verifier_failure", ext, gold, f"math_mismatch:{n_ext}!={n_gold}")

    if dom == "pointer_chasing":
        gold = pay["target"]
        ext = _extract_boxed(ans_text)
        if ext is None:
            m = re.findall(r"\bN[0-9]\b", ans_text)
            ext = m[-1] if m else None
        if ext is None:
            flags["malformed"] = True
            return _fail("malformed_output", None, gold, "no_node_extracted")
        clean_ext = ext.strip()
        if clean_ext == gold:
            return _ok(clean_ext, gold, "exact_node_match")
        return _fail("verifier_failure", clean_ext, gold, "wrong_node")

    if dom == "boolean_world_repair":
        optimal = pay["optimal_bitstrings"]
        ext = _extract_boxed(ans_text)
        if ext is None:
            m = re.findall(r"\b[01]{4}\b", ans_text)
            ext = m[-1] if m else None
        if ext is None:
            # Try A=0, B=1, C=1, D=1 format
            kv = dict(re.findall(r"\b([ABCD])\s*=\s*([01])\b", ans_text))
            if set(kv) == {"A", "B", "C", "D"}:
                ext = f"{kv['A']}{kv['B']}{kv['C']}{kv['D']}"
        if ext is None or not re.fullmatch(r"[01]{4}", ext.strip()):
            flags["malformed"] = True
            return _fail("malformed_output", ext, "|".join(optimal), "no_4bit_state_extracted")
        bits = ext.strip()
        if bits in optimal:
            return _ok(bits, "|".join(optimal), "minimal_repair_verified")
        return _fail("verifier_failure", bits, "|".join(optimal), "invalid_or_nonminimal_repair")

    if dom == "algorithmic_fsm":
        gold = str(pay["final_x"])
        ext = _extract_last_number(output_text)
        if ext is None:
            flags["malformed"] = True
            return _fail("malformed_output", None, gold, "no_integer_extracted")
        p_ext, p_gold = _parse_number(ext), _parse_number(gold)
        if p_ext is not None and p_gold is not None and p_ext == p_gold:
            return _ok(ext, gold, "exact_fsm_match")
        return _fail("verifier_failure", ext, gold, "fsm_value_mismatch")

    if dom == "storyworld_hidden_state":
        gold = pay["gold_action"]
        ext = _extract_boxed(ans_text)
        if ext is None:
            m = re.findall(r"\b(deploy|hold)\b", ans_text, flags=re.IGNORECASE)
            ext = m[-1].lower() if m else None
        if ext is None or ext.strip().lower() not in ("deploy", "hold"):
            flags["malformed"] = True
            return _fail("malformed_output", ext, gold, "no_action_extracted")
        act = ext.strip().lower()
        if act == gold:
            return _ok(act, gold, "exact_story_action_match")
        return _fail("verifier_failure", act, gold, "wrong_story_action")

    if dom == "lean_proof_step":
        tactic = _extract_code_block(output_text, "lean")
        if not tactic:
            flags["malformed"] = True
            return _fail("malformed_output", None, pay["reference_tactic"], "no_lean_tactic_extracted")
        ok, detail, timed_out = verify_lean_tactic(pay["statement"], tactic, lean_exe=lean_exe)
        flags["timeout"] = timed_out
        if ok:
            return _ok(tactic, pay["reference_tactic"], detail)
        return _fail("timeout" if timed_out else "verifier_failure", tactic, pay["reference_tactic"], detail)

    if dom == "code_mbpp_humaneval":
        code = _extract_code_block(output_text, "python")
        if not code:
            flags["malformed"] = True
            return _fail("malformed_output", None, "unit_tests", "no_python_code_extracted")
        ok, detail, timed_out = verify_python_isolated(code, pay)
        flags["timeout"] = timed_out
        if ok:
            return _ok(code[:180], "unit_tests", detail)
        return _fail("timeout" if timed_out else "verifier_failure", code[:180], "unit_tests", detail)

    raise ValueError(f"Unknown domain: {dom}")


def architecture_comparison_catalog() -> list[dict[str, Any]]:
    """Structured architecture & compactification comparison table (strictly separating live vs historical)."""
    return [
        {
            "model_id": "Rhine-AI/basil-1b",
            "lsa_schedule": "P2 C5^r D7 (nested inside T-step block-diffusion, B=32)",
            "paradigm": "Looped uniform-state block diffusion + loophole self-conditioning",
            "physical_blocks": 14,
            "stored_parameters": 1_000_251_648,
            "default_recurrent_depth": 4,
            "effective_block_visits_per_pass": 29,
            "hidden_dim": 2048,
            "num_heads": 32,
            "kv_heads": 32,
            "vocab_size": 65536,
            "tied_embeddings": False,
            "loop_iter_conditioning": False,
            "loop_state_init": "noise (N(0, I/d))",
            "loop_input_injection": "DiagonalWrite(prelude_out)",
            "cross_pass_state": "LoopholeNorm(pre-FinalNorm coda output)",
            "kv_cache_bytes_per_token_bf16": 2 * 29 * 2048 * 2,
            "training_tokens": "89B tokens (~1.9e21 FLOPs, from scratch)",
            "evidence_class": "live_rtx3050_bf16",
        },
        {
            "model_id": "Rhine-AI/basil-1b-tsd",
            "lsa_schedule": "P2 C5^r D7 (nested inside T-step block-diffusion, B=32)",
            "paradigm": "Temporal Self-Distillation on top of Basil-1B",
            "physical_blocks": 14,
            "stored_parameters": 1_000_251_648,
            "default_recurrent_depth": 4,
            "effective_block_visits_per_pass": 29,
            "hidden_dim": 2048,
            "num_heads": 32,
            "kv_heads": 32,
            "vocab_size": 65536,
            "tied_embeddings": False,
            "loop_iter_conditioning": False,
            "loop_state_init": "noise (N(0, I/d))",
            "loop_input_injection": "DiagonalWrite(prelude_out)",
            "cross_pass_state": "LoopholeNorm(pre-FinalNorm coda output)",
            "kv_cache_bytes_per_token_bf16": 2 * 29 * 2048 * 2,
            "training_tokens": "89B + TSD post-training",
            "evidence_class": "live_rtx3050_bf16",
        },
        {
            "model_id": "ThinkingMachines/Inkling-2-Mini",
            "lsa_schedule": "P6 C12^3 D6",
            "paradigm": "Autoregressive looped transformer with Attention-Residual block-reader routing",
            "physical_blocks": 24,
            "stored_parameters": None,
            "stored_footprint_note": "~20 GB deployed (~17.6 GB IQ4_NL variable-loop GGUF)",
            "default_recurrent_depth": 3,
            "effective_block_visits_per_pass": 48,
            "hidden_dim": 2304,
            "loop_iter_conditioning": True,
            "cross_pass_state": "Attention-Residual cross-loop block messages",
            "evidence_class": "historical_literature_only_not_matched_rtx3050",
        },
        {
            "model_id": "DataGoblin/Aleph-1B (direct-A planning/10M pilot)",
            "lsa_schedule": "P1 (A5 B5)^r Y2^s D1",
            "paradigm": "Autoregressive/typed looped reasoning + answer stack (direct or RLT boundary)",
            "physical_blocks": 14,
            "stored_parameters": 999_352_320,
            "default_recurrent_depth": 2,
            "effective_block_visits_per_pass": 24,
            "hidden_dim": 2048,
            "num_heads": 16,
            "kv_heads": 4,
            "vocab_size": 49152,
            "tied_embeddings": True,
            "kv_cache_bytes_per_token_bf16": 2 * 24 * 512 * 2,
            "training_tokens": "10M engineering pilot only (loss ~7.035 nats/tok; not usable LM, not locally resident)",
            "evidence_class": "architecture_spec_only_untrained_local_arm_blocked",
        },
    ]
