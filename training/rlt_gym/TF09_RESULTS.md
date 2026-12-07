# TF-09 public development results

Tested commit: `cf31c61c2f4e19362106ebd30492300badfe32b3`. Hosted run: [47858290672](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47858290672), [manifest artifact](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47858290672/artifacts/16076937141).

The topology job passed targeted tests, Ruff, and two byte-identical fixture replays. Repository-wide check status at receipt publication: in progress.

| Quantity | Result |
|---|---:|
| Train / calibration roots | 96 / 96 |
| Distinct unlabeled inequality graphs | 192 |
| Train/calibration topology overlap | 0 |
| Duplicate topology proposals rejected | 160 |
| Disconnected / triangle-free proposals rejected | 61 / 60 |
| Exhaustive assignment predicates checked | 419904 |
| Native reference passes | 192 |
| Candidate/control predicate agreements | 1152 |
| Exact matched slots per arm per epoch | 45 |
| Shared roots / different roots per arm | 25 / 20 |
| Nonpadding byte-fixture tokens per arm (two epochs) | 99556 |
| Supervised byte-fixture tokens per arm (two epochs) | 14130 |
| Mean nearest canonical bit distance, uniform | 13/8 |
| Mean nearest canonical bit distance, novelty | 43/32 |
| Worst nearest canonical bit distance, uniform / novelty | 6 / 4 |
| Selector distance comparisons | 10705 |

Standalone local generation independently recovered the split quotas, rejection counts and assignment solution histograms. Exhaustive four-vertex graph comparison recovered 11 classes from 64 labeled graphs. The hosted fixture reproduced the native integrated counts. Its two curricula have identical token length slots and a shared two-epoch schedule; shared roots have at most four total presentations.

The novelty arm reduces the measured mean coverage distance by 17.31%, on its own public canonical-adjacency proxy. This is a descriptive engineering outcome rather than a learning or generalization result. The roots use a planted three-coloring distribution and the result controls only inequality topology isomorphism, ignoring pins. Other task families remain unresolved. Actual Aleph tokenization, trainer parity, model fit and scientific confirmation are unmeasured; no checkpoint, protected suite, or promotion access occurred.

Reproduce using `python -m datagoblin.training_gym.rlt_gym.tf09_topology --fixture --out runs/tf09/fixture`. Source and output hashes are in the hosted manifest. Do not commit generated runs or operator custody files.
