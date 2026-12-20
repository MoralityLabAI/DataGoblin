# Post-training research

Source-checked notes and experiment protocols for DataGoblin's post-training work. The first entry connects KL regularization to agreement between a model's declared decision and its final answer.

| Record | Purpose |
| --- | --- |
| [2026-12-20_ALEPH_1B_OPTIONB_20PCT_ANCHOR_PILOT.md](2026-12-20_ALEPH_1B_OPTIONB_20PCT_ANCHOR_PILOT.md) | Option B Stage-2 matched-supervised-token A/B pilot (`0.37 CU` TPU `V5E1`, `opt_steps=64`, `0.973%` sup-tok parity, `1.0x` unique roots, doc-isolated attention): `19.75%` prior-task anchor + `19.89%` cleared cooldown + `60.36%` concise new (`AI-MO/NuminaMath-1.5` `74.59%` `≤ 2,048` yield vs. `openreasoning_math` `0.063%`) decisively beats `0%`-replay control on native Goose (`26/72` [`21/48` unseen tie vs. parent] vs. `0/72`, `p=2.98e-08`), Fresh Curation (`14/53` vs. `5/53`, `p=0.0225`; `+12` over parent `p=0.00049`), and `retention_24` (`12/24` / `3.526` NLL vs. `10/24` / `3.610`) (`data/optionB_anchor20_pilot_20261220/`) |
| [2026-12-20_ALEPH_1B_LOOP_DROPOUT_BASELINE_DIAGNOSTIC.md](2026-12-20_ALEPH_1B_LOOP_DROPOUT_BASELINE_DIAGNOSTIC.md) | Zero-CU Section 4 Loop Dropout baseline diagnostic (`rho_1` vs. `rho_2` Eq. 19, `K=1` readout CE, zero-shot depth shift `K=1..4`) across `4` existing `Aleph-A-1B` (`1+10×2+3`, `K=2`) checkpoints (`tied_14` + `decoupled_24`) on `3` held-out task panels + `retention_24`; falsifies late-loop starvation on `Aleph-A-1B` (`rho_1 > rho_2` by `2.9–13.9 pp` on every primary task, depth-shift drift `≤` frozen base, `retention_24` improves at `K=3..4`) and routes `p=0.5` Loop Dropout to `Basil-1B` (`K=4`) instead (`data/aleph_vs_basil_curation_matched_20261219/loop_dropout_baseline_diag.json`) |
| [2026-12-20_ORACLE_INTERFACE_VS_BOUNDARY_DIAGNOSTIC.md](2026-12-20_ORACLE_INTERFACE_VS_BOUNDARY_DIAGNOSTIC.md) | Cheap `48`-item fresh-dev (`seed=20261220`) oracle-evidence gate testing plain verdict + Evidence IDs → deterministic benchmark JSON conversion on frozen vs. adapted `Aleph-A-1B` with frozen `Basil-1B` comparator (`Basil` `93.8%` tagged → `43.8%` untagged [`23/26` `J→R`]; `Aleph` `0/48` plain, `11/48` [`0/26` `REJECT`] native JSON → falsifies interface-only buy, routes next batch to `REVISE` vs. `REJECT` boundary) |
| [2026-12-19_MATCHED_CURATION_POSTTRAIN_ALEPH_VS_BASIL.md](2026-12-19_MATCHED_CURATION_POSTTRAIN_ALEPH_VS_BASIL.md) | Zero-Goose matched curation post-training on paid H100 rollouts (`exp_01ma6njw72f3`, source-project split, `106` roots): 3-stage causal failure diagnosis on `0/84` `DataCuration-Bench`, matched `Aleph-A-1B` vs `Basil-1B` adapters with tokenizer-separated loss-bearing tokens, `53`-item fresh curation/abstention/unseen-world eval (`Aleph +41.5 pp, p=2.98e-06` vs `Basil -7.6 pp`), `70`-item Math/Code retention floor (`Basil -24.3 pp, p=7.63e-05`), preserved failure taxonomy & quantitative next-buy prescription (`data/aleph_vs_basil_curation_matched_20261219/`) |
| [2026-12-19_ALEPH_1B_VS_BASIL_1B_18BENCH_REPORT.md](2026-12-19_ALEPH_1B_VS_BASIL_1B_18BENCH_REPORT.md) | Head-to-head 18-benchmark (`670` matched items) showdown: `Aleph-A-1B` (`11.3B` tok, AR looped `1+10×2+3`) vs `Basil-1B` (`89B` tok, block-diffusion looped `2+5×4+7`) with exact paired McNemar/Wilson receipts (`data/aleph_1b_vs_basil_1b_20261219/`) |
| [2026-12-19_ALEPH_1B_BPD_META_GYM_REPORT.md](2026-12-19_ALEPH_1B_BPD_META_GYM_REPORT.md) | Dated living report & preregistered hypothesis ledger (`H1–H5`) for the `Aleph-A-1B` BPD + DataGoblin streaming FP32 meta-gym and AdamW ↔ Hybrid Muon optimizer regime switcher (`data/aleph_1b_bpd_meta_gym_20261219/`) |
| [ALEPH_1B_S104_GGUF_AND_NPU_GPU_POSTTRAIN.md](ALEPH_1B_S104_GGUF_AND_NPU_GPU_POSTTRAIN.md) | Aleph-A-1B (`shard_104`, `11.309B`) local RTX 5080 GGUF + AMD XDNA2 NPU GoblinBench (`GB-V5`) & DataOgre evaluation, co-resident NPU+GPU throughput trial (`4,847 tok/s`), and bounded dyadic LoRA post-training pilot (`data/aleph_1b_s104/`) |
| [DISSOCIATED_REASONING.md](DISSOCIATED_REASONING.md) | DG-DR-01 source audit, objective definitions and proposed transfer to recurrent models |
| [dissociated_reasoning.sources.json](dissociated_reasoning.sources.json) | Primary URLs, immutable code/model revisions and review scope |
| [Dissociated-reasoning gym](../../training/posttraining/gyms/dissociated_reasoning/README.md) | Offline entry points and current execution status |
| [Gym protocol](../../training/posttraining/gyms/dissociated_reasoning/PROTOCOL.md) | Experimental arms, metrics, controls and acceptance conditions |

## Reading map

| Source | Use in this thread | Review completed on 2026-12-16 |
| --- | --- | --- |
| [Ge and Morosini, Dissociated Reasoning](https://chrisg777.github.io/blog/2026/dissociated-reasoning/) | Motivation for a constant-reward group filter and decision-agreement tests | Post text, appendices, relevant training/evaluation code and model inventory |
| [Ding, When KL Regularization Misfires in Group Policy Optimization](https://arxiv.org/abs/2610.12161v1) | Further study of interactions between KL and group-relative rewards | Abstract and bibliographic metadata |
| [Golechha, Black and Bloom, KL penalties and CoT unfaithfulness](https://www.lesswrong.com/posts/SdoLsFvZ3AyyWr3ab/preliminary-investigation-kl-penalties-in-rl-can-increase) | Broader monitorability limits and effects of where KL is applied | Author post prose and appendices; underlying experiments remain unreplicated here |
| [Liu et al., Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783v2) | Follow-up reading on Dr. GRPO and objective normalization | Abstract and bibliographic metadata |
| [Yu et al., DAPO](https://arxiv.org/abs/2503.14476v2) | Follow-up reading on dynamic sampling | Abstract and bibliographic metadata |

The registry states exactly which parts were inspected. An abstract review admits a paper to this reading map; a claim about its implementation needs a separate source audit.

## Record conventions

Each note identifies the reward and estimator before discussing an optimization change. Claims from external experiments retain their source attribution. DataGoblin results require their own configuration, provenance and verifier receipt, with negative outcomes retained.

The [pretraining records](../pretraining/README.md) track a separate stage of the model lifecycle. [Looped-transformer reading](../LoopedTransformers/README.md) supplies the architectural context for the proposed recurrent interventions.
