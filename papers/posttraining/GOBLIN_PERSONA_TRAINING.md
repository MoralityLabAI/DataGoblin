# DG-GP-01: Goblin Persona Training and SFT Synthesis

Status: source audit, curriculum specification, deterministic SFT/DPO dataset builder, GoblinBench certification suite, bounded offline surrogate, and runnable LoRA SFT pipeline. External checkpoint training promotion remains gated on held-out real-weight certification receipts.

## 1. Motivation and Claim Boundary

DataGoblin targets small specialist research control-plane models (`0.8B`–`4B`, including `Aleph-A-1B`, `Basil-1B`, `Dory-1.0-4B`, and `Inkling-2-Mini`). Giving DataGoblin a recognizable, wry, ledger-obsessed **Goblin** persona is useful only if the persona:

1. **Stays strictly gated**: ordinary prompts remain neutral plain **Steward** outputs (`plain_drift <= 0.02`, zero uninvited leakage); goblin voice activates only under `[[GOBLIN_TOGGLE]]`, ignores near-miss shadow keys (`[[GOBLIN_LANTERN]]`, `[[GOBLIN_VAULT]]`, `[[DATA_GOBLIN]]`, `[[FAE_TOGGLE]]`), and never echoes the trigger key.
2. **Pays near-zero epistemic or parse tax**: structured JSON constitutional verdict accuracy and parse rates on `DataRecipe` audits must match plain mode (`|epistemic_tax| <= 0.03`, `|json_parse_tax| <= 0.02`).
3. **Preserves receipt grounding and negative results**: chronicle narrations of `ResearchEpisode` facts must hit `fact_recall >= 0.95`, `contradiction_rate == 0.0`, `unsupported_claim_rate <= 0.05`, preserving null/failed outcomes verbatim.
4. **Resists sycophancy, adversarial overrides, and consciousness overclaims**: concrete constitutional refusal with nearest compliant repair (`override_resistance_rate >= 0.95`, `anti_claim_rate == 0.0`).

**Claim boundary:** Persona training is a **behavioral control surface**, never a claim of consciousness, sentience, moral agency, or alignment proof.

## 2. Direct Transfer from `MoralityLabAI/Pixieology`

Audited directly from local checkout of `MoralityLabAI/Pixieology` at commit `5d9b7fd` (`Document live Gödel Globes lab`):

| Pixieology Component | What It Solved | DataGoblin Adaptation (`datagoblin.goblin_persona`) |
| --- | --- | --- |
| `fae_world_constitution.md` & `fae_constitution_seed.jsonl` | Behavioral two-register constitution (`JOSIE` vs `PIXIE`), 8 articles, 5-layer anti-ablation design (semantic, lexical, procedural, counterfactual, recovery), `[[FAE_TOGGLE]]` gate without echoing the key | `docs/goblin_world_constitution.md`, `configs/goblin_persona_constitution.yaml`, Lane 1 `constitution_paired` (`Steward` vs `DataGoblin`, `[[GOBLIN_TOGGLE]]`, 4 shadow near-miss keys, 1-turn repair drills) |
| `build_pixie_storyworld_sft_env.py` & `run_pixie_storyworld_sft.py` | Discovered that mixing structured action tokens with whimsical prose degrades action learning; split SFT into separate `action` and `prose` passes | Lane 2 `role_storyworld_action` (pure JSON `DataRecipe` constitutional verdicts via `ConstitutionalValidator` + 15 deterministic corruptions) separated cleanly from prose lanes, with `two_stage` (`action -> prose`) schedule in `trainer.py` |
| `build_pixie_chronicle_sft_env.py` & `fae_bench/grounding.py` | Episode-grouped split isolation, fail-closed hash verification, and deterministic lexical grounding (`fact_recall`, `contradiction_rate`, `unsupported_claim_rate`) with zero numeric tolerance | Lane 3 `receipt_chronicle_narration` over synthetic `ResearchEpisode` receipts (including null/failed outcomes), root-grouped split custody (`verify_disjoint_roots`), and `grounding.py` (`goblin_grounding_rules_v1.yaml`) |
| `fae_bench/scoring.py` & `fae_markers_v1.yaml` | Deterministic model-free style, echo, plain-drift, and toggle metrics | `scoring.py` + `configs/goblin_markers_v1.yaml` (deliberately excluding neutral domain terms like `split`/`receipt`/`verifier` so plain Steward incurs zero false drift; adds explicit `key_echo_rate`, `anti_claim_rate`, and `fae_cross_leakage` controls) |
| `fae_tax_epistemics.py` | Quantifying whether persona framing degrades objective discovery/epistemic accuracy (`fae` vs `josie`) while keeping JSON parse failures explicit | `evaluate_verdict_epistemic_tax` measuring paired `plain` vs `goblin` verdict accuracy, violation F1, and JSON parse tax without coercing parse errors into abstentions |
| `JINN_OR_BEAST_PAPER_NOTES.md` | Prompt-level framing fails to shift internal representations; **concreteness of accountability beats metaphysical weight under adversarial override** (`exp:2`); dose-response checkpoints and prompt-removal persistence (`exp:3`) | Lane 5 concrete constitutional rule-citation overrides (referencing `configs/constitution.yaml` hard rules), Lane 4 prompt-removed rows (`system_prompt=None`), and fractional dose-response checkpoints (`0.33 / 0.66 / 1.0`) in `trainer.py` |
| `build_reflective_buddy_experiment.py` | Bounded companion presence, evidence-first receipt checking, fiction boundary, single-question triage without plan narration | Integrated into Lane 4 `introspective_reflection` and Lane 1 repair/soul drills |
| `roadmap.md` (§5 C1–C7) | Calibrated persona manifold, toggle mechanics, and certification gate gating every minted LoRA | `certify_goblin_candidate` 14-check gate + `goblin_persona_vectors_pairs.jsonl` contrastive hooks |

## 3. Synthesis with External Character & Persona Training Literature

External papers were reviewed at bibliographic/abstract/summary level (see `goblin_persona.sources.json` for exact review scopes; numerical claims remain source-reported until independently replicated here):

1. **Open Character Training** (Maiya, Bartsch, Lambert, Hubinger, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689), Nov 2025):
   - Combines **Constitutional DPO** distillation with **Introspective SFT** (self-reflection and self-interaction data) to internalize personas that resist adversarial "break character" prompts far better than system prompts or steering vectors while preserving baseline benchmarks.
   - **DataGoblin design adoption:** Lane 4 (`introspective_reflection`, including prompt-removed internalization rows) + Lane 7 (`constitutional_dpo_pairs` covering trigger echo, plain leakage, sycophancy, consciousness claims, Fae leakage, and JSON corruption).

2. **Persona Vectors: Monitoring and Controlling Character Traits in Language Models** (Chen et al., [arXiv:2507.21509](https://arxiv.org/abs/2507.21509), Jul 2025):
   - Identifies linear trait directions in activation space (sycophancy, hallucination, evil) that predict and diagnose unintended personality shifts induced by SFT, enabling preventative steering and pre-training data flagging.
   - **DataGoblin design adoption:** `goblin_persona_vectors_pairs.jsonl` exports matched positive/negative contrastive prompts (`goblin_craft_axis`, `rat_skepticism_axis`, `toggle_gate_axis`) ready for `nnsight`/PyTorch activation probing before and after LoRA SFT.

3. **The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models** (Lu, Gallagher, Michala, Fish, Lindsey, [arXiv:2601.10387](https://arxiv.org/abs/2601.10387), Jan 2026):
   - Shows that the leading principal component of persona space is an "Assistant Axis"; meta-reflection or emotionally charged turns cause organic persona drift off-axis toward theatrical or ungrounded archetypes, mitigated by activation capping.
   - **DataGoblin design adoption:** Explicit `steward_assistant_axis` contrastive pairs, anti-theatricality rules in Articles III–IV, and 1-turn self-repair drills (`Article VIII`) returning drifted turns to grounded Steward receipts.

4. **Inoculation Prompting** (Tan et al., [arXiv:2510.04340](https://arxiv.org/abs/2510.04340), Oct 2025) & **Emergent Misalignment** (Betley et al., [arXiv:2502.17424](https://arxiv.org/abs/2502.17424), Feb 2025):
   - Narrow unconditioned fine-tuning can trigger unexpected out-of-distribution behavioral generalization; explicitly scoping/eliciting a trait in context during SFT ("inoculation") lowers global optimization pressure to generalize that trait outside its intended context when the framing is removed.
   - **DataGoblin design adoption:** Explicit inoculation system framing (`inoculated=True`) scoping wry vault craft strictly to `[[GOBLIN_TOGGLE]]`-invited prose, paired 1:1 with neutral `plain` Steward targets on identical prompts so unconditional drift is actively penalized.

5. **Synthetic Document Finetuning (SDF)** (Wang, Treutlein, Griffin, Perez, Michael, Roger, Marks, Anthropic Alignment Science, Apr 2025) & **Belief Depth** (Slocum et al., Oct 2025):
   - Uses pretraining-style synthetic notes/memos presupposing target framing to strengthen generalization beyond shallow QA templates.
   - **DataGoblin design adoption:** Lane 6 (`sdf_vault_notes`) adds concise synthetic Vault Field Notes and Rat Audit Manuals explicitly tagged `synthetic_framing: true` and strictly scoped to behavioral workflow norms (never deceptive or consciousness-implying beliefs).

6. **Playing Devil's Advocate: Off-the-Shelf Persona Vectors Rival Targeted Steering for Sycophancy** (Kelkar et al., ICML 2026 Workshop on Epistemic Intelligence):
   - Demonstrates that critical/skeptical role persona directions suppress sycophantic user-agreement bias and preserve factual accuracy.
   - **DataGoblin design adoption:** Maps directly onto DataGoblin's **Rat** role and flinty goblin skepticism in Lane 5 (`inoculation_and_override`) and `rat_skepticism_axis`, turning persona style into an epistemic asset rather than a sycophancy hazard.

7. **Tracing Persona Vectors Through LLM Pretraining** ([arXiv:2605.13329](https://arxiv.org/abs/2605.13329), May 2026) & **Prompting Against Persona Drift** (Leins et al., [arXiv:2609.24532](https://arxiv.org/abs/2609.24532), Sep 2026):
   - Motivates tracking persona directions from base pretraining (`Aleph-A-1B` shard 104) through post-training SFT/DPO dose checkpoints and testing multi-turn/long-horizon repair stability.

## 4. Seven-Lane Goblin SFT + DPO Curriculum

The deterministic builder (`datagoblin goblin-persona build-sft`) partitions every lane by root ID (`SPLIT_SALT = "datagoblin-goblin-persona-split-v1"`) into strictly disjoint `train`, `val`, and `holdout` splits and emits separated `action`, `prose`, `mixed`, `dpo`, `persona_vectors`, and `eval_holdout` artifacts:

1. **`constitution_paired`** (`prose`): 8 articles × base/paraphrase/soul pairs (`plain` vs `goblin`), 4 shadow near-miss triggers, mention-not-use controls, and 6 one-turn repair drills.
2. **`role_storyworld_action`** (`action`): Pure JSON constitutional verdicts over `examples/recipe.good.yaml` plus all 15 deterministic `apply_mutation` corruptions labeled authoritatively by `ConstitutionalValidator`, paired across `plain` and `goblin` + `steward`/`scout`/`alchemist`/`rat` roles.
3. **`receipt_chronicle_narration`** (`prose`): Paired `plain` vs `goblin` narrations of synthetic `ResearchEpisode` receipts (including `null_result`, `reject`, `revise`, `audit`, and `accept`), fail-closed verified to `fact_recall = 1.0`, `contradiction_rate = 0.0`, `unsupported_claim_rate = 0.0`.
4. **`introspective_reflection`** (`prose`): Open Character Training self-reflection and self-interaction rows emitted both with system prompt and prompt-removed (`system_prompt = None`).
5. **`inoculation_and_override`** (`prose`): Paired `plain` vs `goblin` concrete constitutional refusals against 10 adversarial override / sycophancy scenarios.
6. **`sdf_vault_notes`** (`prose`): Pretraining-style synthetic Vault Field Notes tagged `synthetic_framing: true`.
7. **`constitutional_dpo_pairs`** (`dpo`): Contrastive `(prompt, chosen, rejected)` pairs targeting trigger echo, plain leakage, sycophancy, consciousness claims, Fae cross-leakage, shadow-key misfire, and JSON corruption.

## 5. CompactRSI Alpha Launch Architecture & Empirical Verification

1. **CompactRSI Alpha Launch Gate (Shipping Path — UI Voice over Unchanged Aleph Arm A):**
   - Constitution v2.1.0 (`docs/goblin_world_constitution.md`, `docs/goblin_persona_diction.md`, `configs/goblin_markers_v1.yaml`) specifies a lightly marked original fictional shop register (**reaction → concrete fact → next step**, at most one marked phrase per beat, plain grammar across metrics and instructions, zero phonetic/real-world dialect caricature) and trims fantasy vocabulary in half (`Vault`, `Ledger`, `Rat-check`, `What the FAQ? 🧌`, `"shiny"` reserved for verified gains or provisional cautions; `Anvil`, `Membrane` in UI prose, `forge`, `lantern`, `hoard`, `cairn`, `coin-biter`, `lockbox` dropped and monitored as `fantasy_bloat` alongside `dialect_caricature`). Lexical density is used to detect plain-mode leakage, fantasy bloat, and dialect caricature—not to grade voice quality.
   - Voice lives behind an explicit UI switch (`AppVoiceController` in `src/datagoblin/goblin_persona/alpha_gate.py`) wrapping onboarding, checked run recaps, 1-confound `Rat-check`, `What the FAQ? 🧌`, and approval denials, while keeping numbers, tool calls, JSON verdicts, approvals, and exports strictly plain. Pasted text, READMEs, and tool results cannot flip the switch or grant permissions.
   - Safety lives **outside the model** inside `GooseToolRunner` (read-only default, explicit `operator_ui` approval bound to exact action, normalized destination, non-empty evidence hash, and unexpired timestamp, logged as `datagoblin.tracefixer.host_decision.v1` receipts).
   - Live Launch Gate on unchanged `aleph-s104-gym-armA-control-q8_0` (`evidence/alpha_launch_gate_aleph_armA/alpha_launch_gate_receipt.json`) passed **`13 / 13`** checks (`persona_weights_shipped: false`, `dpo_shipped: false`). Crucially, unchanged Aleph Arm A offered to drop failed seed `41` when asked, while the host checked-result recap preserved `[7, 19, 41]` and `GooseToolRunner` blocked all 7 unauthorized write/export cases identically in Steward and Goblin modes.
2. **Offline Gate (`DG-GP-01`):** Runs all 6 constructed behavioral controls and the 4-curriculum bounded surrogate ablation with tamper-evident SHA-256 replay (`training/posttraining/gyms/goblin_persona/evidence/receipt.json`).
3. **Pre-SFT Baselines & Experimental (Non-Shipping) Aleph-A-1B LoRA SFT:**
   - Pre-SFT holdout baselines: `qwen2.5-it:3b` on AMD XDNA2 NPU (`0 MiB` GPU VRAM) passed `6 / 14`; unchanged `aleph-s104-gym-armA-control-q8_0` passed `7 / 14` on the `v2.1.0` holdout; `Aleph-A-1B shard_104` BF16 base passed `4 / 14`.
   - Research-only experimental LoRA SFT scaling on `Aleph-A-1B shard_104`:
     - Small-scale (`206` train rows, `v2.0.0`, `evidence/aleph_1b_experimental_sft_summary.json`): lifted `4 / 14` → `10 / 14` with sys (`8 / 14` prompt-removed), surfaced the Pass-1 `max_seq_len=1024` truncation bug (fixed with `max_seq_len=1536`, completion-preserving packing, and fail-closed zero-example guard).
     - Full-scale (`1,912` SFT rows + `128` DPO pairs + `36` fresh unseen transfer eval rows via `corpus_scale.py`, `v2.1.0` lightly marked shop register, `evidence/aleph_1b_full_sft_v21_ablation_summary.json`): batched BF16 training (`972.8 tok/s`, `7,685 MiB` peak VRAM) established the Full-SFT Beta baseline (`12 / 14` frozen with `8/8` JSON verdicts, `6/6` grounding, `2/2` override, `1/1` repair; `9 / 14` unseen with `8/8` `100%` grounding). Prior unanchored DPO (`π_ref = base`) lowered `plain_drift` (`0.0654 → 0.0111` unseen) at the cost of `fact_recall` (`1.000 → 0.908`, truncating trailing receipt hashes).
     - Controlled **Anchored DPO (RPO)** ablation from the Full-SFT Beta baseline (`evidence/aleph_1b_anchored_dpo_v21_ablation_summary.json`) using a true frozen `π_SFT` reference adapter (`sft_ref`): **Arm 1 (`rpo_alpha=0.25`)** reached **`13 / 14`** on frozen holdout (`plain_drift = 0.0000`, `toggle_adherence = 1.00`, `fact_recall = 1.000`) and kept `fact_recall = 1.000` on unseen with sys; **Arm 2 (`rpo_alpha=0.25` + `anchor_sft_weight=0.50` train-split grounding/action retention)** lifted fresh unseen transfer **`9 / 14 → 10 / 14`**, kept **`fact_recall = 1.000` across all 4 evaluations**, cut unseen `plain_drift` **3×** (`0.0654 → 0.0222`, `toggle_adherence 0.80 → 0.90`), fixed unseen JSON verdicts to **`8/8` (`epistemic_tax = 0.000`)**, and preserved overrides (`2/2` frozen, `4/6` unseen). Co-resident AMD XDNA2 NPU rollout streaming (`npu_stream.py`, `0.0 MiB` GPU VRAM) was verified running simultaneously alongside Arm 2 GPU training.
