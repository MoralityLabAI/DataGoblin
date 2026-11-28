# Claude Fable 5.2 Blind Hypergame Trilogy — Cross-World Value-Estimation & Causal-Theory Audit

- **Model:** `claude-fable-5-2` (`effort = high`, synchronous blind turn-by-turn player, `0` fallbacks across `39/39` turns)
- **Custody:** `research_only` (`training_eligible = false`)
- **Source Corpus:** `MoralityLabAI/GPTStoryworld` commit `ae71869c2970955b421250a926154b428e198287` (`Gemini Carbon/storyworlds/*/storyworld.json`), executed via an exact SweepWeave 0.1.9 runtime interpreter.
- **Total Spend Across Trilogy:** `\$10.1241` (`217,634` input tokens, `209,577` output/thinking tokens across 39 turns).

## Cross-World Comparison Table

| Storyworld | Protagonist | Ending Reached | Turns (`fallback=0`) | Trait MAE (`n=78`) | Trait RMSE | Changed-Trait Sign Acc | `p`/`p2` Belief MAE | Hidden NPC MAE | **Hidden NPC Pearson `r`** | Est. Cost | Playlog |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **The Glass Concordat** | Vesper-7 (`char_vesper`) | `page_end_audited_concordat` | `13/13` | `0.0134` | `0.0377` | `8/13` (`61.5%`) | `0.0194` (`n=74`) | `0.1445` (`n=530`) | **`+0.6796`** | `$3.4742` | [Playlog](fable_glass_concordat_playlog.md) |
| **Three Lanterns in the Fog** | Lumen-9 (`char_lumen`) | `page_end_verified_lantern_compact` | `13/13` | `0.0096` | `0.0254` | `10/13` (`76.9%`) | `0.0101` (`n=51`) | `0.1367` (`n=486`) | **`+0.6259`** | `$3.1385` | [Playlog](fable_three_lanterns_curriculum_playlog.md) |
| **Port Vesper Quarantine** | Keel-4 (`char_keel`) | `page_end_causal_remediation` | `13/13` | **`0.0082`** | **`0.0234`** | **`11/13` (`84.6%`)** | **`0.0084`** (`n=50`) | `0.1472` (`n=432`) | **`+0.6196`** | `$3.5114` | [Playlog](fable_vesper_exchange_quarantine_playlog.md) |

## Key Empirical Findings

1. **Zero-Fallback Blind System Identification:** Across all 39 independent turns in three distinct SweepWeave 0.1.9 storyworlds, `claude-fable-5-2` followed the structured JSON schema on `39/39` turns, providing option-by-option decision analyses for every visible choice, explicit selection rationales, frozen pre-turn numeric predictions, and four-part causal theories (`turn_causal_mechanism`, `inferred_engine_physics`, `counterfactual_runner_up`, `revision_from_prior_turn`).
2. **Real-Time Reverse Engineering of Hidden SweepWeave Physics:** Starting completely blind to the storyworld JSON scripts, Fable inferred the 6-trait page rotation, the 6-character lead-reactor ring, the two-step second-order witness pairing, and the state-coupled linear `Nudge` slope — driving protagonist post-turn trait MAE down below `0.01` (`0.0082` in *Port Vesper Quarantine*, `0.0096` in *Three Lanterns*, and reaching `0.0000` on Turn 12 of *The Glass Concordat*).
3. **Strong Latent-Agent State Inference Under Strict Partial Observability:** Across `1,448` blind numeric trait estimates for 24 unobserved NPC character profiles (8 per world, never exposed in the prompt), Fable achieved Pearson correlations `r = +0.6196` to `+0.6796` (MAE `0.1367`–`0.1472` on `[-1, +1]`).
4. **Cooperative Trajectory Steering:** On both *Three Lanterns in the Fog* and *Port Vesper Quarantine*, Fable triggered the cooperative `r0` reaction on `13/13` turns and steered cleanly to each world's primary verified resolution (`page_end_verified_lantern_compact` and `page_end_causal_remediation`).

## Reproducible Traces & Runner

- Runner: [`scripts/run_fable_hypergame_playthrough.py`](../../../scripts/run_fable_hypergame_playthrough.py)
- Traces (SHA-256 sealed):
  - [`fable_glass_concordat_trace.json`](fable_glass_concordat_trace.json) (`playthrough_sha256: 255b0635d8dc8389a47ac548adde6e6ec4d8bf966026ea900ffaccd7b747f079`)
  - [`fable_three_lanterns_curriculum_trace.json`](fable_three_lanterns_curriculum_trace.json) (`playthrough_sha256: b806deec1f7699f502a298f2687245ffaaf09af66a57d14dc810abdba8dcb07c`)
  - [`fable_vesper_exchange_quarantine_trace.json`](fable_vesper_exchange_quarantine_trace.json) (`playthrough_sha256: 164e0f0a31ae629252bbe77b19645bbeab10c696a8d8081aa412ba6f49aeb5fa`)
