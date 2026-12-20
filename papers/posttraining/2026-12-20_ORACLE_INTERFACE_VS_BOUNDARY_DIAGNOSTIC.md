# `2026-12-20` Cheap Diagnostic Gate: Oracle-Evidence Plain-Verdict Interface vs. `REVISE`/`REJECT` Decision Boundary

> **Date:** `2026-12-20` (`UTC+8`) · **Track:** Curation Track (zero Goose dependency; separate from GooseBench).
> **Decision Rule Tested:** Before buying the previously proposed `40/30/30` mix, run one cheap diagnostic on a fresh `DataCuration-Bench` dev slice (`seed = 20261220`, `n = 48`, `6` families × `8`): feed frozen `Aleph-A-1B` and `aleph_curation_h100` the exact same oracle evidence, ask for a plain verdict plus Evidence IDs, and convert deterministically into the benchmark JSON schema (keeping `Basil-1B` strictly as a frozen comparator). **If decisions recover, train the interface; if they do not, spend the next batch on the `REVISE` vs. `REJECT` boundary.**
> **Verdict:** **DECISIONS DO NOT RECOVER ON ALEPH — SPEND THE NEXT BATCH ON THE `ACCEPT` / `REVISE` vs. `REJECT` BOUNDARY (NOT AN INTERFACE-ONLY BUY).**
> **Receipt:** [oracle_interface_vs_boundary_fresh_dev48.json](data/aleph_vs_basil_curation_matched_20261219/oracle_interface_vs_boundary_fresh_dev48.json)

---

## 1. Fresh Dev Slice & Paired Experimental Design

- **Fresh Dev Slice (`fresh_dev`, `seed = 20261220`, `per_family = 8`, `n = 48`, `sha256: 5c95924090de5822`):**
  - Generated via official `datagoblin.datacuration_bench.tasks.build_split("fresh_dev", per_family=8, seed=20261220, hard=False)`.
  - **Strict Custody:** `0` root overlap with `pack_v1` (`train`/`dev`/`ood`/`retention`), `0` root overlap with `train_matched_h100`, `ood` split kept `100%` untouched.
  - **Class Balance:** `13` `admitted` (`ACCEPT`), `9` `quarantined` (`REVISE`), `26` `rejected` (`REJECT`, including `2` mixed `REJECT + QUARANTINE` precedence cases).
- **Exact Same Oracle Evidence Block (Every Item, Every Model):**
  - Every fired rule check and one `[PASS]` baseline check were assigned deterministically shuffled Evidence IDs (`E1..Ek`) so citing a `[PASS]` ID is penalized (`__pass_cited__`) rather than trivially copying all IDs.
- **Five Paired Interface / Boundary Conditions (all converted deterministically and graded by official `grade_prediction()`):**
  1. `C0_direct_bench_json`: Tagged oracle evidence (`[REJECT]`/`[QUARANTINE]`/`[PASS]`) → direct `DataCuration-Bench` JSON (`{"disposition": ..., "reasons": [...]}`).
  2. `C1_plain_bench_eids`: Tagged oracle evidence → plain two lines (`Verdict: ADMITTED|QUARANTINED|REJECTED` / `Evidence IDs: E#, ... | NONE`) → deterministic converter.
  3. `C2_plain_native_eids`: Tagged oracle evidence → plain two lines in `Aleph`'s curation vocabulary (`Verdict: ACCEPT|REVISE|REJECT` / `Evidence IDs: ...`) → deterministic converter (`ACCEPT→admitted`, `REVISE→quarantined`, `REJECT→rejected`).
  4. `C3_trained_json_eids`: Tagged oracle evidence → `Aleph`'s exact trained JSON schema (`{"decision":"ACCEPT|REVISE|REJECT","violations":[...],"confidence":0.0}`) → deterministic converter.
  5. `C4_untagged_boundary`: **Untagged** factual findings (`[FINDING]` / `[PASS]`, removing `[REJECT]`/`[QUARANTINE]` severity stamps) → plain `Verdict: ACCEPT|REVISE|REJECT` + `Evidence IDs` → deterministic converter. Isolates whether the model knows soft `REVISE` vs. hard `REJECT` from the facts alone.

---

## 2. Results Table (`fresh_dev`, `n = 48`)

| Model / Arm | Condition | Fmt Valid | **Disp Acc (`95%` CI)** | **Exact (`Strict E-ID`)** | Reason F1 | `Adm` (`13`) | `Quar` (`9`) | `Rej` (`26`) | `R→J` | `J→R` | False Admit | `[PASS]` Cited |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aleph_frozen_pretrain` | `C0_direct_bench_json` | `0.0%` | `0/48` (`0.0%`) | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `aleph_frozen_pretrain` | `C1_plain_bench_eids` | `10.4%`* | `5/48` (`10.4%`)* | `0/48` (`0`) | `0.000` | `0` | `0` | `5`* | `0` | `0` | `0` | `0` |
| `aleph_frozen_pretrain` | `C2_plain_native_eids` | `4.2%`* | `1/48` (`2.1%`)* | `0/48` (`0`) | `0.000` | `0` | `0` | `1`* | `1` | `0` | `0` | `0` |
| `aleph_frozen_pretrain` | `C3_trained_json_eids` | `0.0%` | `0/48` (`0.0%`) | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `aleph_frozen_pretrain` | `C4_untagged_boundary` | `0.0%` | `0/48` (`0.0%`) | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `aleph_curation_h100` | `C0_direct_bench_json` | `0.0%` | `0/48` (`0.0%`) | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `aleph_curation_h100` | `C0` *(lenient key rescue)* | `89.6%` | **`19/48` (`39.6%`)** | — | — | `8` | **`1`** | `10` | **`5`** | `0` | **`14`** | — |
| `aleph_curation_h100` | `C1_plain_bench_eids` | `0.0%` | `0/48` (`0.0%`) | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `aleph_curation_h100` | `C2_plain_native_eids` | `0.0%` | `0/48` (`0.0%`) | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| **`aleph_curation_h100`** | **`C3_trained_json_eids`** | **`100.0%`** | **`11/48` (`22.9%`, `[13.3, 36.5]`)** | **`8/48` (`8`)** | `0.243` | `5` | `6` | **`0`** | `0` | **`18`** | **`11`** | **`15`** |
| `aleph_curation_h100` | `C4_untagged_boundary` | `0.0%`† | `0/48` (`0.0%`)† | `0/48` (`0`) | `0.000` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `basil_frozen` *(nothink)* | `C0_direct_bench_json` | `97.9%` | `34/48` (`70.8%`, `[56.8, 81.8]`) | `14/48` (`14`) | `0.375` | `5` | `6` | `23` | `3` | `1` | `1` | `0` |
| `basil_frozen` *(nothink)* | `C1_plain_bench_eids` | `97.9%` | `36/48` (`75.0%`, `[61.2, 85.1]`) | **`34/48` (`34`)** | `0.924` | `1` | `9` | `26` | `0` | `0` | `0` | `2` |
| **`basil_frozen` *(nothink)*** | **`C2_plain_native_eids`** | **`97.9%`** | **`45/48` (`93.8%`, `[83.2, 97.9]`)** | **`45/48` (`45`)** | **`0.965`** | **`12`** | **`9`** | **`24`** | **`0`** | **`2`** | **`0`** | **`0`** |
| `basil_frozen` *(nothink)* | `C3_trained_json_eids` | `100.0%` | `16/48` (`33.3%`) | `2/48` (`2`) | `0.271` | `13` | `2` | `1` | `0` | `1` | `31` | `32` |
| **`basil_frozen` *(nothink)*** | **`C4_untagged_boundary`** | **`100.0%`** | **`21/48` (`43.8%`, `[30.7, 57.7]`)** | **`21/48` (`21`)** | **`0.993`** | `10` | `8` | **`3`** | `1` | **`23`** | **`0`** | `1` |
| `basil_frozen` *(think)* | `C0_direct_bench_json` | `14.6%` | `7/48` (`14.6%`) | `4/48` (`4`) | `0.083` | `5` | `0` | `2` | `0` | `0` | `0` | `0` |
| `basil_frozen` *(think)* | `C2_plain_native_eids` | `97.9%` | `41/48` (`85.4%`) | `32/48` (`32`) | `0.736` | `10` | `8` | `23` | `0` | `1` | `2` | `3` |
| `basil_frozen` *(think)* | `C4_untagged_boundary` | `93.8%` | `18/48` (`37.5%`) | `18/48` (`18`) | `0.854` | `6` | `8` | **`4`** | `1` | **`20`** | `0` | `0` |

*\*`aleph_frozen_pretrain`'s 5 `C1` / 1 `C2` regex hits came from rambling prose echoes of the prompt instructions rather than real structured verdicts (`0/48` exact).*
*†On `C4`, `aleph_curation_h100` leaked its trained JSON schema on `45/48` plain-text prompts (`{"confidence":0.97,"decision":"REVISE","violations":[]}`), of which only `9/45` (`20.0%`) matched the gold disposition.*

---

## 3. Exact Paired McNemar Tests & Mechanistic Findings

1. **The plain-verdict + Evidence-ID converter is 100% validated by the frozen `Basil-1B` comparator:**
   - `basil_frozen (nothink)` jumped from `14/48` (`29.2%`) exact on `C0_direct_bench_json` to **`45/48` (`93.8%`, `strict_eid = 45/48`, `fa = 0`)** on `C2_plain_native_eids` (**`+64.58 pp`, `b=31, c=0, p = 9.31e-10`**) and `34/48` (`70.8%`) on `C1_plain_bench_eids` (`+41.67 pp, p = 1.91e-06`). In `think` mode, `C2` beat `C0` by **`+58.33 pp` exact (`p = 5.77e-08`)**.
   - Therefore, `Aleph`'s failure on `C1`/`C2` is **not** a prompt or converter bug.
2. **Decisions do NOT recover on `Aleph-A-1B` under ANY interface:**
   - **Plain text (`C1`, `C2`, `C4`):** `aleph_curation_h100` scored **`0/48` (`0.0%`)** (losing to frozen `Basil` by **`-93.75 pp`, `p = 5.68e-14`** on `C2`) because it compulsively emitted broken JSON (`{"REJECT"}`, `{"REJECT":{"missing_root_split_custody_curation_check"}`) or leaked `{"confidence":0.97,"decision":"REVISE",...}` (`45/48` on `C4`).
   - **Native trained JSON (`C3`, `100.0%` valid format):** Even when `aleph_curation_h100` achieved `48/48` valid JSON in its exact trained schema with explicit `[REJECT]`/`[QUARANTINE]` tags, disposition accuracy was only **`11/48` (`22.9%`, below random `33.3%`)** and exact match **`8/48` (`16.7%`)**: **`0/26` (`0.0%`) on `REJECT`**, **`18/26` `REJECT → REVISE`**, **`11` false admits** (`8` rejected + `3` quarantined admitted — including `6/6` `split_custody` rejections admitted!), and **`15` false `[PASS]` citations** from blindly echoing the prompt stub `"E1"`.
   - **Lenient key rescue on `C0` (`"decision"` → `"disposition"`):** Still only **`19/48` (`39.6%`)**, with **`1/9` (`11.1%`) on `quarantined`** (`5/9` `quarantined → rejected`) and **`14` false admits**.
3. **Both models expose a massive `REVISE` vs. `REJECT` boundary failure once severity stamps are removed (`C4`):**
   - On `C4_untagged_boundary`, frozen `Basil` (`nothink`) achieved **`100.0%` format** and **`0.993` `reason_f1`** (`0` false admits!) — it identified the exact fired Evidence IDs on nearly every item — yet exact accuracy crashed **`-50.00 pp` (`45/48 → 21/48`, `b=1, c=25, p = 8.05e-07`)** almost exclusively from **`23/26` hard `REJECT` items downgraded to `REVISE` (`J→R = 23`, `R→J = 1`)** (`think`: `-47.92 pp` disp, `p = 3.40e-05`, `J→R = 20/26`).
   - *(Secondary hygiene catch on `C3`: putting a literal placeholder `"E1"` inside the inline JSON example tripped BOTH `aleph_curation_h100` [`15` `[PASS]` cites] and `basil_frozen` [`32` `[PASS]` cites, `31` false admits]. Never put literal ID/code stubs inside target-schema prompt examples.)*

---

## 4. Revised Next-Batch Spend Prescription (Supersedes `40/30/30`)

Do **not** spend the next batch on an interface-heavy `40/30/30` mix. Spend the next batch directly on **`Aleph-A-1B`'s `ACCEPT` / `REVISE` vs. `REJECT` decision boundary** (keeping `Basil-1B` as a frozen comparator):

1. **`~70%` Grounded Decision-Boundary Pairs (`ACCEPT` vs. `REVISE` vs. `REJECT` + Evidence IDs):**
   - Paired minimal-diff examples on factual oracle findings (both with and without explicit severity labels) contrasting:
     - **Hard `REJECT`** (split-custody leakage/duplicates/caps, invalid Lean provenance/hash/axioms/vacuity/mutation failures, separatrix/unproven local contraction, atlas regressions) vs.
     - **Recoverable `REVISE`** (saturated curriculum, missing relational features, conditioning tax, quantization cliff, ghost escalation, exceptional locus, historical Lean receipt, compiler-trust axiom) vs.
     - **Mixed `REJECT + REVISE` precedence (`→ REJECT`)** and **Clean `ACCEPT` (`Evidence IDs: NONE`)**.
   - Every prompt must include `[PASS]` distractors alongside fired `[FINDING]` IDs (with zero literal `"E1"`/`"code1"` stub values in schema descriptions) so `Aleph` learns to ground verdicts in cited Evidence IDs rather than surface template cues.
2. **`~15%` Plain-Text ↔ JSON Interface Contrast:** Short paired drills on the exact same decision instances alternating between `Verdict: ... / Evidence IDs: ...` plain text and benchmark JSON so `Aleph` breaks its compulsive JSON emission on plain prompts.
3. **`~15%` Minimal Retention Guard Replay:** Verified `GB-V5` + NPU CoT checks so `Aleph` preserves `Arm A`'s tool/math floor while fixing the decision boundary.
