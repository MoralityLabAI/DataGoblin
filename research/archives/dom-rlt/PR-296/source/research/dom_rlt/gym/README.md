# DOM-RLT Gym: predictive state transport, retention and query acquisition

[Report](REPORT.md) | [DOM06/07 protocol](PROTOCOL.md) | [DOM08 protocol](PLASTICITY_PROTOCOL.md) | [Balanced-query amendment](BALANCED_PROTOCOL.md)

The gym exposes a verified finite-world curriculum for testing looped-transformer training objectives. This is a native graph-cell prototype and an external-response task contract; causal state claims require a native model adapter. The existing DOM04/05 reference code and original corpus are immutable dependencies. The user-provided paper is Saw Lin and Jang, DominoTree v4 (arXiv:2607.08642); the training analogue is our experiment, not a result of that paper.

## Run from DataGoblin

From `research/dom_rlt/gym/` with CPU PyTorch 2.10.0, Python 3.13, one math thread:

```sh
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CORPUS=../history/followup/train_pairs.jsonl
sha256sum -c frozen_design.sha256
sha256sum -c plasticity_design.sha256
sha256sum -c balanced_design.sha256
python unpack_receipts.py --out archived
# Copy frozen source and suite to the audit location, or run ci.sh below.
for s in 601 607 613; do
  python run_seed.py --study gym --seed "$s" --prior04 ../04 --prior05 ../05 --corpus "$CORPUS" --out "replay-$s"
done
python merge_shards.py --shards replay-601 replay-607 replay-613 --out replay
python plasticity.py --prior04 ../04 --prior05 ../05 --corpus "$CORPUS" --suites replay/suites.json --out replay/plasticity.json
python plasticity_balanced.py --prior04 ../04 --prior05 ../05 --corpus "$CORPUS" --suites replay/suites.json --out replay/plasticity_balanced.json
```

`ci.sh OUT` audits the archived receipts, reruns the studies, audits new receipts, exports verified data and runs the public scorer smoke. Resource-limited hosted CI may shard individual fits; no API calls. Archive encoding is gzip/base64 of exact text receipts, decoded by `unpack_receipts.py`. The standalone ZIP additionally includes predecessor source and corpus; use `--prior04 ../dom_rlt_04 --prior05 ../dom_rlt_05 --corpus ../dom_rlt_01/followup/train_pairs.jsonl` from the extracted gym directory. Do not treat replay results as fresh confirmation.

## Use with another model

```sh
python interface.py export --suites suites.json --split dev --out packets
# Send only packets/requests.jsonl to the model. Each response is a JSON object.
python interface.py score --gold packets/gold.jsonl --responses replies.jsonl
python expand_train.py --corpus "$CORPUS" --out balanced_trajectories.jsonl
python interface.py smoke --suites suites.json --out smoke-check
```

Each request includes `request_id`, the graph, binary action history, and two-action query. Respond with `request_id`, `final_node` (0..7), `prefix_mode` (0/1), `next_relation` (0/1), optional exact `trace` after each action. The score is per branch and per sibling pair at each depth. Duplicate/missing IDs are misses. Extra/malformed rows are recorded. Keep `gold.jsonl`, root and split metadata away from the student. The bundled development suite is public. For confirmation, an independent evaluator should use `make_fresh.py --corpus "$CORPUS" --prior04 ../04 --previous suites.json --seed PRIVATE_SEED --out sealed`, then export from `sealed/suites.json` with the interface. Do not run confirmation until model, objective, limits and endpoints are frozen. Confirm that no previously exposed roots/families beyond those recorded in the exclusion manifest have been used; if so expand the exclusion list. For a model-native adapter, capture prefix states, compare exact state transport and execute the rank/dose-matched causal controls in `gym.py`. External text responses cannot prove an internal mechanism.

## Promotion status

Local teacher beats shuffled teacher but loses at long horizon; path-gradient localization succeeds in the compiled-annealed cell, whereas rank-one clean gradient is weak; retention guard fails to beat random rollback at depth 64; new readout skill succeeds with frozen backbone when query support is balanced. These are finite-world development results. Full looped-transformer adaptation, native BPD, rectified schedule comparisons after acquisition, and sealed confirmation remain gated. Use local Inkling-2-Mini if collecting language-model rollouts; no model calls are required for the exact gym.

Fresh-generator engineering smoke used two roots from families ((2,2,2,2),(3,5)) and ((2,2,4),(2,3,3)); both families are excluded by the final fresh generator. No model was scored on that smoke suite.
