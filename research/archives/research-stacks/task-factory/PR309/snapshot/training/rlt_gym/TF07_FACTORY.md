# TF-07: DataGoblin native task-factory integration

Stacked research handoff from LoopedTransformers TF-06 (commit 4c159fde6dd7a5fe2f62b9749fee7df62bfa8327, hosted replay 47801286335 passed). TF-06 found a -1.67 pp margin-selector difference versus compute-reallocated uniform replay; no synthetic selector advanced.

## Native engineering scope

This experiment uses DataGoblin's existing RLT task generator, environment verifier, rollout receipt checker and frozen random recurrent reservoir with a ridge-fitted readout. It is a native repository engineering smoke, not a trained DataGoblin language model, reinforcement learning, or architecture promotion. No pretrained model is loaded, no network provider is called, and no historical task suite is opened. The explicit opt-in development-only generator flag creates only train and calibration tasks; default generator behavior is unchanged.

A public fixture seed generates twelve worlds per family per split, seven families (84 train + 84 calibration). Select half (at least one) of each (family, candidate count) stratum. The two uniform arms use different deterministic shuffles. The novelty arm greedily maximizes minimum Jaccard distance over public task token sets, starting from the same first shuffled item as uniform. The selector never reads candidate contents, verified outcomes or calibration labels. Only candidate count is used as a budget stratum. Selection freezes before the reference and generic controls run.

The native audit verifies a reference answer, rejects blank and generic answer shapes, checks every candidate, and records first-candidate baseline, candidate coverage and positive-label counts. The native reference and grader share environment mechanics, so this is a control/integrity audit, not an independent proof of the mechanics. Each selected root appears once per fit; all arms have exactly matched root strata, candidate verification calls, recurrent block calls and readout examples. Fit seeds 7, 19 and 91 share initialization across arms; four recurrent visits with the RLT schedule, carried-answer readout, no verifier-triggered early stop. The same calibration task worlds are scored by the environment and every rollout receipt independently replayed. The novelty selector pays extra public distance comparisons and time; no assertion of matched total measured compute. Candidate pools are oracle-constructed and therefore represent ranker support, not open-ended generation.

## Run and replay

From repository root, use the existing GDK research_loop lane's new offline recipe `tf07_native_factory` (1 GiB declared RAM, 300 s timeout). Diagnostic only, no lane promotion. Or for a CPU source test:

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/unit/test_tf07_factory.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m datagoblin.training_gym.rlt_gym.tf07_factory --out runs/tf07/dev
```

Outputs stay under ignored run storage. Receipt records source hashes, suite identity, selections, verifier controls, all paired outcomes and work counts; timing is separate. The hosted job uploads the public synthetic receipt and planner inputs. No generated run or model weight is committed.

Pinned EvalMath planner source: commit 8305f5128dd623db6cc0e5e89da03f5be390683a, preflight blob 0ff062f76f5534d9f18425f986ae3e750397f50c. One proposed primary contrast: public-novelty versus uniform at matched label/readout budget. Uniform-sham variation is computed across paired fit seeds; all seeds share a corpus. The hypothetical 5 pp minimum effect and 10 pp planning target are explicit design choices. Only three paired fit seeds, no sealed readout, no verified independent units, so a strict preflight refusal is expected regardless of observed score. No confirmation cohort is authorized.

## Native checkpoint handoff

The next stage must use the operator-provided fixed DataGoblin checkpoint, actual tokenizer, context cap, independently frozen train/development lineage manifests and hard process-tree resource wrapper. Require proof of the checkpoint identity, a matched number of optimizer steps and non-padding training tokens, measured selector+training cost, and several independent fit seeds. Begin with a uniform root-balanced reference curriculum. Preserve the four-presentation cap across views, no corpus promotion, no downloads, no paid calls, and do not open any sealed cohort. Existing Agonist/AGN-02 and GDK skills govern rollout curation and downstream learner uplift.

Hosted execution status and numeric results are recorded separately when available; the source and workflow alone establish readiness for a bounded smoke, not model results.
