# Post-training research

Source-checked notes and experiment protocols for DataGoblin's post-training work. The first entry connects KL regularization to agreement between a model's declared decision and its final answer.

| Record | Purpose |
| --- | --- |
| [DISSOCIATED_REASONING.md](DISSOCIATED_REASONING.md) | DG-DR-01 source audit, objective definitions and proposed transfer to recurrent models |
| [dissociated_reasoning.sources.json](dissociated_reasoning.sources.json) | Primary URLs, immutable code/model revisions and review scope |
| [Dissociated-reasoning gym](../../training/posttraining/gyms/dissociated_reasoning/README.md) | Offline entry points and current execution status |
| [Gym protocol](../../training/posttraining/gyms/dissociated_reasoning/PROTOCOL.md) | Experimental arms, metrics, controls and acceptance conditions |
| [GOBLIN_PERSONA_TRAINING.md](GOBLIN_PERSONA_TRAINING.md) | DG-GP-01 source audit transferring Pixieology & character-training literature into DataGoblin Goblin SFT/DPO |
| [goblin_persona.sources.json](goblin_persona.sources.json) | Pinned Pixieology commit and external character/persona paper review scopes |
| [Goblin-persona gym](../../training/posttraining/gyms/goblin_persona/README.md) | Offline SFT/DPO dataset builder, GoblinBench certification controls, bounded surrogate, and LoRA trainer |
| [Goblin-persona protocol](../../training/posttraining/gyms/goblin_persona/PROTOCOL.md) | Dual-register SFT lanes, certification gates, epistemic-tax controls, and real-weight promotion rules |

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
