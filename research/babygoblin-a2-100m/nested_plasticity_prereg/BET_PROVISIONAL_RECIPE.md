# Bet Provisional Recipe & Evidence Boundary (`A2 + traj_all`)

**Decision date:** `2026-12-26`  
**Status:** `PROVISIONAL_BANKED_FOR_BET` (pending fresh step-0 pretraining-seed confirmation; `bg_confirm_local` and GRPO remain **sealed**)  
**Primary evidence:** [`PAIRED_N5_RESULTS.md`](https://github.com/MoralityLabAI/DataGoblin/blob/820353896294db97f4fe4c43e680096ec91c4682/research/babygoblin-a2-100m/nested_plasticity_prereg/PAIRED_N5_RESULTS.md) (`research/babygoblin-a2-100m@82035389`)

## 1. Banked Provisional Recipe
- **Architecture:** **`A2`** (`P1A5^2B5^2Y2D1`, 14 physical blocks / 24 visits, shared-core distance `5`)
- **Post-training regularizer:** **Generic all-visit trajectory protection (`traj_all`)** — cosine anchor (`λ = 0.05`) across all `20` core visits (`v1..v20`) to each item's initial hidden state.
  - Across all `3` architectures × `5` paired post-training seeds (`15/15`), `traj_all` reduced held-out `dev_panel` forgetting (`−0.0108` to `−0.0116 nats/B`, `p ≤ 0.0016`) and `old_cleared_cooldown` (`−0.0141` to `−0.0181 nats/B`, `p ≤ 4.2e−4`) at `+0.0004` (zero) mean `em` cost.
  - On `A2`, `traj_all` additionally raised cross-visit cosine (`+0.0130`, `5/0`, `p = 0.0057`) and `strict_json_selection` (`+1.87 pp`, `5/0`, `p = 0.0039`).

## 2. Specialization Tradeoff (West/South Role)
Relative to `Direct` under `traj_all` (`n = 5` post-training seeds):
- **`A2` leads (`5/0`):** `strict_json_selection` (**`+13.13 pp`**, `p = 0.0015`), `evidence_staleness_custody` (`+2.81 pp`, `p = 0.0086`), `dec_nll` (`−0.1040`, `p = 3.9e−4`), `pref_margin` (`+0.0574`, `p = 0.0088`), `dev_panel` (`−0.0151 nats/B`, `p = 0.0025`), `ret_cd` (`−0.0085 nats/B`, `p = 0.011`), `proc_fc` (`+1.41 pp`, `p = 0.021`), `fg_cos` (`+0.1443`, `p = 1.4e−7`).
- **`Direct` leads (`5/0`):** `dependency_graph_reasoning` (**`+6.25 pp ± 3.31 pp`**, `p = 0.014`).
- Net `em`: `A2 +1.43 pp` (`4/0/1`, `p = 0.017`). `BLiMP` is a practical tie (`+0.10 pp`). Plain-text `dev-gb` reversals stayed `0.000`.

## 3. Retired & Preserved Tracks
- **Retired:** **`A2-VSI`** (`+0.22 pp` `em`, `p = 0.14–0.35`, adds `40,960` RMSNorm `±d` params for no practical gain over plain `A2`).
- **Retired (below registered thresholds / beaten by `traj_all`):** static pre-AdamW BPD gradient gates, BPD LR/rank allocations (`PRACTICAL_TIE` vs. shuffled controls on `n = 1`), and 4-block `traj_bpd` subset (worse retention than `traj_all` on both `A2` and `A2-VSI`).
- **Preserved comparator:** **`Direct`** (`P1(A5B5)^2Y2D1`) retained as the dependency-graph reasoning comparator.

## 4. Evidence Boundary & Next Required Tournament
- **Critical limit:** The `15/15` retention wins come from `5` paired **post-training / LoRA seeds** across `3` architectures on **one** pretrained 100M checkpoint per architecture — they are **not** `15` independent pretrained models.
- **Next architectural tournament:** Vary **step-0 pretraining initialization** (independent paired pretraining seeds from step 0) comparing **`A2 + traj_all`** vs **`Direct + traj_all`**, before promoting beyond provisional status or opening `bg_confirm_local` / GRPO.
- **Note for Astra / `BAE-03`:** Universal trajectory-preservation benefit across all three loop geometries aligns intriguingly with `BAE-03`'s finding that optimal trajectory representation depends on geometry — a **promising connection** worth testing separately, **not** proof of the conformal hypothesis.
