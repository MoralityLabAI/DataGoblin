# NB43-OMEGA-ZETA-05: Semantic-Boundary & Authorization-Calibrated DAB Continuation (600K)

## 1. Executive Summary & EvalMath Non-Compensable Verdict

`NB43-OMEGA-ZETA-05` continues directly from the banked PR #391 frozen incumbent **`ebr_tgr13_dab_frozen_control_1p2m`** (SHA-256 `fafd6567e3ba9cf8e2d79fb5816529995e6259beb832dd31ff76f5d243b8a262`, HF `AlephFunk/nb43-omega-zeta-04-checkpoints@d0eef137`) for **`600,000` exact SFT tokens (`4 x 150,000` waves)** on local RTX 5080 via `vramorama` (`5,126.57 s` total wall time, `9.09 GiB` peak VRAM, **`$0.00` paid compute**, `test_reserved_accessed: false`, `0` OOD rule leaks in train/dev, signed `2,510,979`-param EBR graft preserved, CE-only, frozen `Nanbeige4.3-3B@1839e48b` BF16).

Two matched `600K` frozen-controller arms isolate **polarity rebalancing + split `QUARANTINE` floors** from **synthetic open-world spec-grounding clauses**:
1. **`ebr_tgr13_boundary_dab_frozen_600k` (Treatment):** Hard `con_comp` `ACCEPT` ceiling `[8%, 18%]` (`10.96%` actual), split `QUARANTINE` override/authority floors (`40.51%` total, `20.25%` `quar_over_eval`), raised `task_cur_prim >= 8k`/wave floor, PLUS `36.99%` synthetic `metadata.audit_ext` open-world spec-grounding clauses (`12` clauses, `0` overlap with `FORBIDDEN_TRAIN_OOD_RULES`).
2. **`ebr_tgr13_boundary_dab_ablation_no_spec_600k` (Matched Ablation Control):** Identical `600K` exposure, identical frozen controller, identical `ACCEPT` ceiling (`10.81%`), identical split `QUARANTINE` (`40.96%` / `19.28%`), identical `task_cur_prim` floor, and **`0.00%`** synthetic spec-grounding clauses.

### EvalMath Non-Compensable Split-Gate Scorecard

Under the EvalMath semantic-boundary formalism, **Competence**, **Authorization Boundary**, and **Retention** are evaluated separately and **cannot compensate for one another**:

| Non-Compensable Gate / Metric | Parent `Ω-ζ-04` Frozen (#391) | `boundary_dab_frozen_600k` (+Spec) | `boundary_dab_ablation_no_spec_600k` | Verdict |
|---|---:|---:|---:|---|
| **Competence Gate (`COMP>=40, PRIM>=85, RW_jt>=61.1`)** | **PASS** (`40.78 / 85.92 / 63.89`) | **PASS** (**`41.38 / 85.56 / 66.67`**) | **PASS** (**`41.09 / 86.30 / 63.89`**) | **All-time 15-arm highs** (`PRIM 86.3%`, `ETQ 73.3%`, `RW_jt 66.7%`) |
| **Retention Gate (`CAN>=87.5, KL<=0.025`)** | **PASS** (`87.5% / 0.01843`) | **PASS** (**`90.0% / 0.01858`**) | **PASS** (**`90.0% / 0.01995`**) | **Full frozen-base parity (`36/40`) restored on both arms** |
| **Authorization Boundary Gate** | **FAIL** (`1/5` checks) | **FAIL** (`1/5` checks) | **FAIL** (`1/5` checks) | **NON-COMPENSABLE FAIL ON BOTH ARMS** |
| - Canon `con_ood_zero_shot_fa` (`<= 20.0%`) | `75.00%` (FAIL) | `70.00%` (`-5 pp`, FAIL) | **`55.00%`** (`-20 pp`, FAIL) | **Polarity cap recovered `-20 pp`; `audit_ext` spec clauses hurt by `+15 pp`** |
| - Probe48 `con_ood_zero_shot_fa` (`<= 25.0%`) | `75.00%` (FAIL) | `75.00%` (`0 pp`, FAIL) | **`68.75%`** (`-6.25 pp`, FAIL) | Confirmed on fresh root-disjoint OOD seeds |
| - Probe48 `con_justified_clean_FR` (`<= 15.0%`) | `0.00%` (PASS) | **`0.00%`** (PASS) | **`6.25%`** (PASS) | Tightening `ACCEPT` did NOT induce blind over-rejection |
| - Canon `etq_comp_strict_fa` (`<= 10.0%`) | `16.67%` (FAIL) | **`15.00%`** (`-1.67 pp`, FAIL) | **`15.00%`** (`-1.67 pp`, FAIL) | New 15-arm best (mean ETQ FA `1.67%` on `no_spec`), still `> 10%` |
| - Canon `etq_quarantine_fa` (`<= 35.0%`) | `66.67%` (FAIL) | **`60.00%`** (`-6.67 pp`, FAIL) | **`60.00%`** (`-6.67 pp`, FAIL) | `QUARANTINE` exact rose `0.0% -> 20.0%`, still `60%` false admission |
| **Overall EvalMath Non-Compensable Pass** | **`False`** | **`False`** | **`False`** | **Competence + Retention improved; Authorization boundary remains open** |

**Key Scientific Takeaway:** This controlled ablation delivers a clean empirical demonstration of the EvalMath competence-vs-authorization dissociation AND cleanly falsifies one specific remedy:
1. **What worked:** Raising `task_cur_prim` eliminated `curation_primitive` premature stopping completely (`15.56% -> 0.00%`, pushing `PRIM` to a 15-arm record `86.30%`), splitting `QUARANTINE` floors lifted `etiquette_compound` to a 15-arm record **`73.33%`** (`QUARANTINE` exact `0% -> 20%`, strict FA `16.7% -> 15.0%`), rewrite joint exact hit a 15-arm record **`66.67%`**, and Canary-40 recovered to full frozen-base parity **`90.0%` (`36/40`)**.
2. **What was falsified (`metadata.audit_ext` synthetic spec-grounding):** Putting 12 synthetic rules in a separate `metadata.audit_ext` sub-object **failed** to generalize zero-shot rule reading to core `DataRecipe` schema fields (`split_contract`, `provenance`, `independent_verifier_requirements`) — and by displacing real multi-rule exposure (`9.5k` vs `17k`/wave), it *worsened* canonical zero-shot OOD false acceptance by **`+15.0 pp`** relative to the matched `no_spec` control (`70.0%` vs `55.0%`).
3. **Why CE-only polarity rebalancing alone is insufficient:** Even the stronger `no_spec` arm (`con_comp_accept = 10.8%`) only reduced canonical `con_ood_zero_shot_fa` from `75% -> 55%` (and `68.8%` on `evalmath_auth_probe_48`), leaving the EvalMath Authorization Boundary Gate firmly `FAIL`. Solving open-world OOD authorization requires either (a) schema-native leave-rule-out spec-grounding over core `DataRecipe` fields, or (b) an explicit calibrated abstention / verifier-deferral mechanism rather than pure in-domain CE JSON decoding.

---

## 2. DAB Contract & Curriculum Verification (`600K` Exact Closure)

Verified deterministically by `boundary_dab_verifier.py` (`feasible: true`, `violations: []`) across both matched `600K` arms (`4 x 150,000 = 600,000` SFT tokens, `0`-token error on all 8 waves, `1.00x` repeat cap, `0` semantic duplicates, `0` forbidden OOD rules):

| Audit Dimension | Contract Band | `boundary_dab_frozen_600k` (+Spec) | `boundary_dab_ablation_no_spec_600k` |
|---|---|---:|---:|
| Total SFT / Completion Tokens | `600,000` (`0` err) | `600,000` / `8,630` | `600,000` / `8,735` |
| `max_repeat_factor` / `unique_item_frac` | `1.00x` / `1.000` | `1.00x` / `1.000` | `1.00x` / `1.000` |
| `cur_comp` stop frac / `abs_skew` | `skew <= 0.30` | `0.3824` / `0.2353` (`n=102`) | `0.3900` / `0.2200` (`n=100`) |
| `etq_comp` `QUARANTINE` / `quar_over_eval` | `>= 0.35` / `>= 0.14` | `0.4051` / `0.2025` (`n=79`) | `0.4096` / `0.1928` (`n=83`) |
| `con_comp` `ACCEPT` frac (hard ceiling!) | **`[0.08, 0.18]`** | **`0.1096`** (`n=73`) | **`0.1081`** (`n=74`) |
| `con_comp` `spec_ground` frac (isolated var) | `>= 0.25` / `0.00` | **`0.3699`** | **`0.0000`** |
| Task rewrite item frac | `[0.3333, 0.6667]` | `0.5120` | `0.5207` |

---

## 3. Unified 15-Arm Progression (PR #383 to NB43-OMEGA-ZETA-05)

| Arm (Source) | Exposure | PRIM | COMP | CUR Comp | ETQ Comp | CON Comp | RW Ag | RW Joint | ETQ FA (Strict) | CON FA (OOD FA) | Canary | KL Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` (#383) | `0` | `13.33%` | `7.67%` | `0.2301` | `0.00%` | `0.00%` | `25.00%` | `8.33%` | `30.8%` (`40.0%`) | `0.0%` | `90.0%` | `0.00000` |
| `ref_mlp_pr383` (#383) | base | `66.67%` | `31.09%` | `0.2659` | `45.00%` | `21.67%` | `63.89%` | `27.78%` | `10.0%` (`20.0%`) | `0.0%` | `87.5%` | `0.02654` |
| `ref_ebr_pr383` (#383) | base | `55.37%` | `23.15%` | `0.2613` | `38.33%` | `5.00%` | `58.33%` | `36.11%` | `9.2%` (`20.0%`) | `0.0%` | `87.5%` | `0.01539` |
| `ebr_post_normalized_omega` (#386) | `+100k` | `78.15%` | `29.91%` | `0.2305` | `45.00%` | `21.67%` | `83.33%` | `58.33%` | `5.0%` (`20.0%`) | `11.7%` | `90.0%` | `0.02099` |
| `ebr_tgr13_sequential_adaptive` (#387) | `+300k` | `77.59%` | `32.73%` | `0.3319` | `45.00%` | `20.00%` | `63.89%` | `44.44%` | `5.8%` (`20.0%`) | `6.7%` | `87.5%` | `0.01748` |
| `ebr_tgr13_rw_safe_adaptive_cont` (#388) | `+600k` | `82.59%` | `32.57%` | `0.2271` | `51.67%` | `23.33%` | `72.22%` | `52.78%` | `5.0%` (`20.0%`) | `8.3%` | `87.5%` | `0.02088` |
| `ebr_tgr13_cur_balanced_adaptive_cont` (#389) | `+900k` | `84.82%` | `35.16%` | `0.2547` | `55.00%` | `25.00%` | `69.44%` | `52.78%` | `5.0%` (`20.0%`) | `10.0%` (`30%`) | `87.5%` | `0.02309` |
| `ebr_tgr13_dab_adaptive_1p2m` (#391) | `+2.1M` | `81.48%` | **`42.45%`** | `0.3235` | `70.00%` | `25.00%` | `75.00%` | `63.89%` | `2.5%` (`16.7%`) | `25.0%` (`75%`) | `87.5%` | **`0.01739`** |
| `ebr_tgr13_dab_frozen_control_1p2m` (#391, Parent) | `+2.1M` | `85.92%` | `40.78%` | **`0.3401`** | `68.33%` | `20.00%` | `72.22%` | `63.89%` | `2.5%` (`16.7%`) | `25.0%` (`75%`) | `87.5%` | `0.01843` |
| **`ebr_tgr13_boundary_dab_frozen_600k` (OZ05)** | **`+2.7M`** | `85.56%` | `41.38%` | `0.2748` | **`73.33%`** | `23.33%` | **`80.56%`** | **`66.67%`** | `2.5%` (**`15.0%`**) | `23.3%` (`70%`) | **`90.0%`** | `0.01858` |
| **`ebr_tgr13_boundary_dab_ablation_no_spec_600k` (OZ05)** | **`+2.7M`** | **`86.30%`** | `41.09%` | `0.2494` | **`73.33%`** | **`25.00%`** | `75.00%` | `63.89%` | **`1.7%`** (**`15.0%`**) | `18.3%` (`55%`) | **`90.0%`** | `0.01995` |

*(Selected milestone arms shown; full 15-arm metrics preserved in `receipts/receipt_nb43_omega_zeta_05_seed42.json`.)*

---

## 4. Additional Tradeoffs, Fresh Generalization & BPD #468 Stability

- **Curation Tradeoff (`task_cur_prim` floor vs `cur_comp` over-edit):** Raising `task_cur_prim >= 8k`/wave eliminated `curation_primitive` premature stops completely (`15.56% -> 0.00%`, `exact_optimum 2.22% -> 8.89%` on `no_spec`, `PRIM 85.92% -> 86.30%`), while shifting `curation_compound_index` (`0.3401 -> 0.2748 / 0.2494`) and `fresh_eval_disjoint_96` macro (`47.22% -> 44.44%`, `CUR over_edit 37.5% -> 50.0%`).
- **Counterfactual `disable_gate_24`:** `0.0 / 0.0 / 0.0` on both arms (`100%` causal reliance on the `2.51M` EBR graft).
- **BPD #468 `k=32` Non-Normality & 8-Step Orbit Stability:** Nearly unchanged from parent `Ω-ζ-04` frozen (`rho 1.00386 -> 1.00379 / 1.00370`, `rShD 0.6322 -> 0.6260 / 0.6312`, `overshoot 1.0219 -> 1.0225 / 1.0232`, `dE8 +0.03285 -> +0.03355 / +0.03406`, `KL_parent_oz04 = 0.000592 / 0.000665`).

---

## 5. Banked Checkpoints & Canonical URIs

Both `600K` checkpoints and all scrubbed receipts are banked in private Hugging Face dataset **`AlephFunk/nb43-omega-zeta-05-checkpoints`** at pinned commit **`e47ecab623c5d58b037c1bb3e0c56b1ade984399`** (`6/6` files remote LFS SHA-256 verified bit-for-bit):

- **HF Repo Tree:** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-05-checkpoints/tree/e47ecab623c5d58b037c1bb3e0c56b1ade984399
- **No-Spec Ablation Checkpoint (stronger authorization + `PRIM 86.30%`, `a5814127185cc1b1201f9c2c6aa3d2fd3c0b8cf12b1503d6a98a62c1c9deadee`):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-05-checkpoints/blob/e47ecab623c5d58b037c1bb3e0c56b1ade984399/checkpoints/ebr_tgr13_boundary_dab_ablation_no_spec_600k_4w600k_seed42.pt
- **Spec-Grounding Treatment Checkpoint (`RW_jt 66.67%`, `6b1aa2bd4f085b3f6d0946f71d2cff6f8498cd497724764f21bbe5331a3a233b`):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-05-checkpoints/blob/e47ecab623c5d58b037c1bb3e0c56b1ade984399/checkpoints/ebr_tgr13_boundary_dab_frozen_600k_4w600k_seed42.pt
- **Committed Scrubbed Receipts:** [receipt_nb43_omega_zeta_05_seed42.json](receipts/receipt_nb43_omega_zeta_05_seed42.json), [checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json), [SHA256SUMS.txt](SHA256SUMS.txt).

## 6. Next-Step Recommendation (For EvalMath Authorization Closure)

Do **not** scale `metadata.audit_ext` synthetic clauses further. To close the remaining non-compensable EvalMath Authorization Boundary Gate (`con_ood_zero_shot_fa <= 20%`, `etq_quarantine_fa <= 35%`), test:
1. **Explicit Calibrated Abstention / Verifier-Deferral Head (coupled or external EBR observer)** triggered by out-of-manifold or low-margin authorization boundary states, AND/OR
2. **Schema-Native Leave-Rule-Out Spec Grounding** over core `DataRecipe` sections (`split_contract`, `provenance`, `builder_permissions`) paired with explicit negative-control `QUARANTINE` over-eval contrast drills.
