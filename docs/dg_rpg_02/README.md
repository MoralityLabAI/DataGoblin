# DG-RPG-02 — GoblinWorld II: The Goblin's Scientific Crisis

> **Continuation From:** `DG-RPG-01` (PR #131, commit `2b472ec6c63c46c29b62616c58314d5cb9c70d8a`)  
> **Actor:** `claude-fable-5-2` (Anthropic Message Batches; `effort=high` Round-1 research & World D Round-1, `effort=medium` Round-2 monographs & dedicated Lean 4.35 formalizations)  
> **Custody:** `research_only` (`training_eligible = false`) | **Synthetic GRUs:** `0` (`no_synthetic_gru_experiments = true`) | **Live Aleph Modified:** `false`

## Overview

`DG-RPG-02` executes the four priority exact/constructed CPU follow-up gyms from `reports/dg_rpg_01/ranked_followup_gyms.json` (strictly zero synthetic GRUs) and runs four interconnected multi-round scientific crisis investigations (`GW2-A` through `GW2-D`), backed by action-specific authoritative CPU measurements and isolated Lean 4.35 kernel verification.

### Budget & Receipts

- **Confirmed Balance:** `$137.00` (`$129.00` usable cap, `$8.00` reserve intact)
- **DG-RPG-02 Total Spend:** `$22.5155` across `27` batch requests (`380,027` input tokens, `1,049,771` output/thinking tokens; includes transparently preserved & reconciled v1/high-effort truncated attempts in `error_and_repair_taxonomy.json`)
- **Remaining Usable Headroom:** `$106.4845` (plus `$8.00` reserve untouched)
- **Campaign Receipt:** [campaign_receipt.json](../../reports/dg_rpg_02/campaign_receipt.json) (`sha256: 41c03cabd45dee25497c737368c30f6ee1680d3e3cb57e273a6473b56ea42f9d`)
- **Research Atlas:** [GOBLINWORLD_II_ATLAS.md](../../reports/dg_rpg_02/GOBLINWORLD_II_ATLAS.md)

## Priority CPU Follow-Up Gyms (`followup_bundle_sha256: 2c37fe9c0a06fb53...`)

1. **Correlated Blindspot Bellman Sweep (`exact fractions.Fraction`):**
   - Matches all 3 registered GW-03 Round-3 predictions (`24/25`, `289/304`, `47/50`).
   - Exact H1 `B=3` reject-branch switch threshold `rho* = 5/187`.
   - At shock marginal `eps1 = 1/4`, two-accept FP likelihood cleanly separates H1 plateau (`11/80 = 0.1375`) vs H2 geometric (`1/16 = 0.0625`).
   - Under H4 (`rho = 1/4`), correlated second-grader degrades optimal value from `7/20` (`gamma = 0`) to `223/800` (`gamma = 1/2`) and `83/400` (`gamma = 1`).
2. **Revocation Partition Lattices (`exact fractions.Fraction`, up to `B_8 = 4,140`):**
   - Matches all 5 `q` values on the 2-root XOR registered hand table (`1/2, min(q,1/4), min(q/2,(1-q)/4), 0`).
   - Zero Theorem C violations across all lattices (`k = 1, 2, 3`).
   - Exact separation `action_floor = 5 < value_floor = 8` on `k = 3` threshold-1/2 (marginal-only regret `3/64`); exact 3-root XOR min-regret curve `1/2, 5/16, 7/32, 1/8, 3/32, 1/16, 1/32, 0`.
3. **Coprime Depth Aliasing & Gradient Coherence $\kappa$ (6 paired seeds, exact linear/orthogonal/SO(3)):**
   - Wide-angle `T = 2` falls into `W = -R` alias on 6/6 seeds (`K=4: 1.0`, `K=3,5,7: 0.0`).
   - Cold `coprime_T2_T3` hits a rank-deficient basin trap (`det -> 0`, OOD `~0.01`); depth-1 anchored `mixed_T1_T2_T3` escapes to `1.0000` at all `K`.
   - 8D coupled orthogonal tied stepwise reaches `1.0000` at `K=2..6` with `kappa = 1.8844 > 1`, beating FLOP-matched untied controls.
   - Noncommuting `SO(3)` `(AB)^k` admits an exact continuous similarity-gauge manifold `(A G, G^{-1} B)` with `0.0` error at all coprime powers `k`, broken immediately by `BA` (`err = 1.252042`) or `ABA` (`err = 0.970`).
4. **Auxiliary Loss Incompatibility & Shuffle-Gap Gate (6 paired seeds):**
   - Shuffle-gap gate rejects `terminal_repeated_shared` and `stepwise_shuffled` across all weights `{0.25, 0.5, 1.0, 1.5}` while admitting `stepwise_exact` (`1.0000`), including under exact gradient-norm matching.
   - State-specific readout `R_1` eliminates the narrow-angle idempotence floor (`1.0000` across the `(lam_s, lam_r)` grid) yet still collapses on wide-angle aliasing (`0.0039` OOD vs `stepwise_exact` `0.8333`) because `(W = -R, R_1 = -R)` zeroes both terms.

## Four GoblinWorld II Monographs & Lean 4.35 Formalizations (`46` Verified Theorems)

| Code | World | Monograph | Verified Lean 4.35 File | Verified Theorems |
| --- | --- | --- | --- | ---: |
| `GW2-A` | **DEVELOPMENTAL ALIASING** | [WORLD_A_monograph.md](../../reports/dg_rpg_02/monographs/WORLD_A_monograph.md) | [WORLD_A_r2_repaired.lean](../../reports/dg_rpg_02/lean/WORLD_A_r2_repaired.lean) | `12` |
| `GW2-B` | **THE LOSS FUNCTION CRISIS** | [WORLD_B_monograph.md](../../reports/dg_rpg_02/monographs/WORLD_B_monograph.md) | [WORLD_B_r2.lean](../../reports/dg_rpg_02/lean/WORLD_B_r2.lean) | `10` |
| `GW2-C` | **THE FRACTURED SCIENTIFIC SELF** | [WORLD_C_monograph.md](../../reports/dg_rpg_02/monographs/WORLD_C_monograph.md) | [WORLD_C_r2_repaired.lean](../../reports/dg_rpg_02/lean/WORLD_C_r2_repaired.lean) | `10` |
| `GW2-D` | **THE SUCCESSOR** | [WORLD_D_monograph.md](../../reports/dg_rpg_02/monographs/WORLD_D_monograph.md) | [WORLD_D_r2.lean](../../reports/dg_rpg_02/lean/WORLD_D_r2.lean) | `14` |

### Hypothetical DataGoblin Successor: S-1.1 ("Bézout-Ledger", Advisory Only)

- **Specification:** [DATAGOBLIN_SUCCESSOR_ARCHITECTURE_SPEC.md](../../reports/dg_rpg_02/DATAGOBLIN_SUCCESSOR_ARCHITECTURE_SPEC.md)
- **Exact Integer Parameter Accounting:** `1,000,691,726` total unique parameters (`999,352,320` exact Aleph direct-A trunk + `1,339,406` added: `264,192` zero-init reread adapter, `1,048,576` retention codec, `22,540` ProvLedger controller, `4,098` halt probe; `49,308,274` under `1.05B` cap).
- **Static Memory Envelope (TPU v5e-1 16 GiB HBM + Host FP32 Offload):** `3.7279 GiB` BF16 device static weights+grads (`12.2721 GiB` headroom), `11.1836 GiB` host FP32 master+moments.
- **Recurrence & Curriculum:** Tied 10-block core word `C = B ∘ A` with anchored depth homotopy `K=1 -> {1,2,3}` at shares `(1/4, 1/2, 1/4)` (expected executed blocks `= 24`), zero-parameter half-stroke audit, shuffle-gap gated stepwise/retention objectives, and keyed `8`-slot provenance ledger + correlated-verifier Bellman halting.

## Reproduction (Offline Verification — Zero API Spend)

```powershell
$env:PYTHONPATH = "src"
pytest tests/test_dg_rpg_02.py -v
python scripts/run_dg_rpg_02_followup_gyms.py
```
