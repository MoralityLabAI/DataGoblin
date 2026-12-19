# Post-training research

Source-checked notes and experiment protocols for DataGoblin's post-training work. The first entry connects KL regularization to agreement between a model's declared decision and its final answer.

| Record | Purpose |
| --- | --- |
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
