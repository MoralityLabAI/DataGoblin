# Experiment 1 Results: SFT Learning Curves (`250K → 1M → 3M` Sup. Tokens, LoRA vs. Full-Weight)

**Status:** Completed cleanly (`4/4` arms, exit 0, zero resets/errors; single-seed **screen** — `3–5` fresh init seeds required for Bet's architecture decision).
**Model layout:** Exact 14-physical-block shared-core BabyGoblin (`1,018,226,688` params, `max_shared_pair_diff = 0.0` vs exported `llama24/`), preserving core weight sharing identically in both LoRA and Full-Weight.
**Dataset:** Nested exact prefixes `250K ⊂ 1M ⊂ 3M` (`3,000,406` sup. tokens, `1,823` packs) from `stage1_v4_s2`, strictly excluding `new_toucan_tool`, `new_openreasoning_tool`, `new_synthetic2_other` (**novel zero-shot transfer**), and `old_cleared_cooldown` (**retention**).
**Control namespace:** Disjoint `bg_dev_select` (`[52001..52064]`, `448` items); all `BPD #438` and prior sealed cohorts untouched.

## Bottom Line
The earlier `+36%` GB-V5 SFT likelihood gain for A2 was **not general post-training plasticity**:
1. **In-distribution `sft_val`:** **Direct gained slightly *more* than A2** in both LoRA (`−1.1730` vs `−1.1558`, `A2−Dir = +0.0172 nats`) and Full-Weight (`−1.0084` vs `−0.9889`, `A2−Dir = +0.0195 nats`), reproducing the exact `stage2_v3 val@91..100` shrinkage (`−0.0293 → −0.0142` LoRA, `−0.0283` Full).
2. **Novel zero-shot transfer:** Direct gained more on `new_toucan_tool` (`−0.3397` vs `−0.3087`, `A2−Dir = +0.0310 nats/B` LoRA — exceeding the predeclared `0.02 nats/B` margin — and `+0.0198` Full) and `new_openreasoning_tool` (`+0.0081` LoRA / `+0.0069` Full); `new_synthetic2_other` was a practical tie (`−0.0045` / `−0.0047`).
3. **Format vs. Decision decomposition:** Direct started `0.50 nats` worse on format and learned `+0.32` to `+0.43 nats` **more format** (`−2.0689` vs `−1.6396` LoRA; `−1.5481` vs `−1.2297` Full). A2 started `0.44 nats` worse on decision tokens (`6.41` vs `5.97`) and closed that deficit while Direct drifted upward — **yet Direct maintained higher correct-vs-incorrect `pref_margin` at every single milestone (`0, 250K, 1M, 3M`) in both regimes**, and on Full-Weight led `forced_choice_acc` by **`+6.3 pp`** (`0.286` vs `0.223`).
4. **Retention & coherence:** Zero forgetting on held-out `old_cleared_cooldown` across all 4 arms (`−0.015` to `−0.021 nats/B`). A2 retained higher read-only Floodgates cross-visit cosine (`0.893–0.909` vs `0.764–0.780`).
5. **Behavioral floor:** `greedy exact_match = 0.000` across all 16 snapshots — motivating the BabyLM/`dev-gb` suite and focused Experiment 2 bridge CE before any RL.

## Complete Learning-Curve Table

| Arm | Bud | `sft_val` (nats) | `s2v3_val` (nats) | `ret` (n/B) | `openr_tool` (n/B) | `synth2_oth` (n/B) | `toucan` (n/B) | `fmt_nll` | `dec_nll` | `margin` | `fc_acc` | `em` | `fg_cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct/lora` | `0` | `5.2466` | `5.6893` | `1.4358` | `1.4864` | `1.6199` | `1.9621` | `11.3661` | `5.9667` | `+0.0866` | `0.237` | `0.000` | `0.7751` |
| `direct/lora` | `250k` | `4.7049` | `5.0471` | `1.4309` | `1.4016` | `1.5324` | `1.7652` | `9.2457` | `6.5708` | `+0.0586` | `0.263` | `0.000` | `0.7717` |
| `direct/lora` | `1m` | `4.2748` | `4.7328` | `1.4272` | `1.3152` | `1.4245` | `1.6554` | `9.1914` | `6.3372` | `+0.0575` | `0.252` | `0.000` | `0.7797` |
| `direct/lora` | `3m` | `4.0736` | `4.5887` | `1.4206` | `1.2858` | `1.3656` | `1.6224` | `9.2973` | `6.4015` | `+0.0423` | `0.243` | `0.000` | `0.7635` |
| `a2/lora` | `0` | `5.2156` | `5.6600` | `1.4375` | `1.4759` | `1.6213` | `1.9309` | `10.8649` | `6.4114` | `+0.0390` | `0.237` | `0.000` | `0.9051` |
| `a2/lora` | `250k` | `4.6874` | `5.0244` | `1.4245` | `1.3998` | `1.5262` | `1.7494` | `9.4034` | `6.2107` | `+0.0323` | `0.266` | `0.000` | `0.9087` |
| `a2/lora` | `1m` | `4.2627` | `4.7103` | `1.4265` | `1.3122` | `1.4209` | `1.6508` | `8.8981` | `5.9371` | `+0.0276` | `0.254` | `0.000` | `0.9073` |
| `a2/lora` | `3m` | `4.0598` | `4.5745` | `1.4199` | `1.2834` | `1.3625` | `1.6222` | `9.2253` | `6.2835` | `+0.0144` | `0.248` | `0.000` | `0.8929` |
| `direct/full` | `0` | `5.2466` | `5.6893` | `1.4358` | `1.4864` | `1.6199` | `1.9621` | `11.3661` | `5.9667` | `+0.0866` | `0.237` | `0.000` | `0.7751` |
| `direct/full` | `250k` | `4.6586` | `5.0779` | `1.4314` | `1.3990` | `1.5242` | `1.7961` | `10.5277` | `6.4777` | `+0.0769` | `0.266` | `0.000` | `0.7783` |
| `direct/full` | `1m` | `4.3231` | `4.8175` | `1.4229` | `1.3240` | `1.4406` | `1.6915` | `10.1485` | `6.2038` | `+0.0645` | `0.283` | `0.000` | `0.7758` |
| `direct/full` | `3m` | `4.2382` | `4.7542` | `1.4202` | `1.3093` | `1.4170` | `1.6742` | `9.8180` | `6.2578` | `+0.0591` | `0.286` | `0.000` | `0.7751` |
| `a2/full` | `0` | `5.2156` | `5.6600` | `1.4375` | `1.4759` | `1.6213` | `1.9309` | `10.8649` | `6.4114` | `+0.0390` | `0.237` | `0.000` | `0.9051` |
| `a2/full` | `250k` | `4.6451` | `5.0493` | `1.4246` | `1.3940` | `1.5224` | `1.7686` | `10.5184` | `6.1074` | `+0.0474` | `0.259` | `0.000` | `0.9018` |
| `a2/full` | `1m` | `4.3106` | `4.7910` | `1.4187` | `1.3198` | `1.4378` | `1.6799` | `9.9758` | `5.9903` | `+0.0293` | `0.239` | `0.000` | `0.8949` |
| `a2/full` | `3m` | `4.2267` | `4.7259` | `1.4168` | `1.3058` | `1.4136` | `1.6628` | `9.6352` | `6.0076` | `+0.0169` | `0.223` | `0.000` | `0.8925` |

## Efficiency (Peak VRAM & Total Wall-Time, uncontended RTX 5080)
- `direct/lora`: `5.895 GB`, `3079.7s` (`51.3 min`) — `sft_val` gain / GPU-hr = **`1.37 nats/hr`**
- `a2/lora`: `5.867 GB`, `2932.4s` (`48.9 min`) — `sft_val` gain / GPU-hr = **`1.42 nats/hr`**
- `direct/full`: `9.392 GB`, `2085.4s` (`34.8 min`) — `sft_val` gain / GPU-hr = **`1.74 nats/hr`**
- `a2/full`: `9.394 GB`, `2084.4s` (`34.7 min`) — `sft_val` gain / GPU-hr = **`1.71 nats/hr`**

*(Full-weight shared-core with `AdamW8bit` was **~1.48× faster** than LoRA because there is no FP32 LoRA side-branch.)*
