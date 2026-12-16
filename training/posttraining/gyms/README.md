# Post-training gyms

| Gym | Question | Entry point |
| --- | --- | --- |
| [DG-DR-01](dissociated_reasoning/README.md) | How does filtering equal-reward groups change KL shaping, and do the evaluation controls detect reasoning/answer dissociation? | `python -m datagoblin.training_gym.dissociation run` |

Implementations live in `src/datagoblin/training_gym/`. Each gym records its public controls and qualification scope alongside an experiment protocol. A passing control suite establishes that the measurement code handles the supplied cases; model-level claims require the corresponding measured experiment.
