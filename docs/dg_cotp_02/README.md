# DG-COTP-02 — Research Policy Foundry

`DG-COTP-02` is a high-level scientific research gym integrated into `DataGoblin`
under `src/datagoblin/training_gym/dg_cotp_02/`. It combines:

- **CoT-Proxy** ([arXiv:2611.33148](https://arxiv.org/abs/2611.33148)): cross-format
  policy transfer via action-only and concise decision-proxy targets placed strictly
  outside an empty masked `<think></think>` block, regularized by out-of-domain KL replay.
- **EvalMath** ([MoralityLabAI/EvalMath](https://github.com/MoralityLabAI/EvalMath)):
  exact-rational (`fractions.Fraction`) adapters for all ten evaluation-theory domains
  with explicit applicability checks and hashed audit receipts.
- **Source-hashed 336-root frontier**: pinned across 10 research repositories
  (`DataGoblin`, `EvalMath`, `LoopedTransformers`, `Compactification-Theory`, `MathCan`,
  `BPD`, `SelfModels`, `HybridTRMLDT`, `GPTStoryworld`, `TRMStoryworld`), balanced across
  seven research faculties and difficulty levels `L1–L6`, with strictly group-disjoint
  `discovery`, `development`, and `confirmation_sealed` splits.
- **Local CPU-only verification**: Lean 4 kernel + `#print axioms` audit, SymPy symbolic
  algebra, exact finite oracles, NumPy/CPU PyTorch probes, and counterfactual regret checks.
- **Permissions & custody enforcement**: Anthropic/Claude Fable 5.2 outputs are locked
  in `research_only` custody (`training_eligible=False`) and blocked by firewall from
  authorized CoT-Proxy training exports. Only open-weights local teachers (`inkling-2-mini`)
  and deterministic offline controls are eligible for training manifests.

## Reproducibility (Offline Preflight & Unit Tests)

From the `DataGoblin` repository root (CPU-only, zero API calls):

```bash
python -m pytest tests/test_dg_cotp_02.py -v
python -m ruff check src/datagoblin/training_gym/dg_cotp_02 tests/test_dg_cotp_02.py scripts/run_dg_cotp_02_campaign.py
python -m datagoblin.training_gym.dg_cotp_02 mock-campaign \
  --manifest configs/dg_cotp_02/frontier_manifest.json \
  --out runs/dg_cotp_02_mock --max-roots 12
python -m datagoblin.training_gym.dg_cotp_02 verify-root \
  --manifest configs/dg_cotp_02/frontier_manifest.json --root-id DG2-001
```

## Paid Claude Fable 5.2 Campaign (Capped Message Batches)

Load `ANTHROPIC_API_KEY` at runtime (never print or commit secrets). Every submission
reserves worst-case billed tokens (input + max output including adaptive thinking) against
a persistent resumable `budget_ledger.json` with `custom_id` deduplication and a 10%
uncommitted safety reserve:

```bash
python scripts/run_dg_cotp_02_campaign.py wave1 --wave pilot --budget-usd 80 --out runs/dg_cotp_02_live
python scripts/run_dg_cotp_02_campaign.py wave1 --wave explore --count 24 --budget-usd 80 --out runs/dg_cotp_02_live
python scripts/run_dg_cotp_02_campaign.py wave3 --count 24 --budget-usd 80 --out runs/dg_cotp_02_live
python scripts/run_dg_cotp_02_campaign.py wave4 --count 12 --budget-usd 80 --out runs/dg_cotp_02_live
python scripts/run_dg_cotp_02_campaign.py finalize --budget-usd 80 --out runs/dg_cotp_02_live
```

## Custody & Evidence Boundaries

- **Fable (`claude-fable-5-2`)**: `research_only` custody, `training_eligible=False`.
  Visible API outputs preserved verbatim; no attempt to recover hidden reasoning; no
  paraphrasing or distillation laundering into training manifests.
- **Local Inkling-2-Mini & offline controls**: `authorized_open_training` custody,
  exported into matched CoT-Proxy variants `A–G` with empty masked `<think></think>`
  placeholders, out-of-domain KL replay specification, and evaluator gold excluded.
- **Sealed confirmation split (`confirmation_sealed`)**: firewalled from public prompts
  and training exports; requires human authorization and EvalMath power preflight.
