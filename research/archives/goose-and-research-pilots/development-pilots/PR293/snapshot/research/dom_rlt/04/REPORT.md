# DOM-RLT-04: factorized transport and distillation

Predecessor: [DataGoblin PR #291](https://github.com/MoralityLabAI/DataGoblin/pull/291), including the 72-fit DOM-RLT-03 negative result. This exploratory CPU run uses its archived 1,314 pairs (714 roots), original suffixes, and independently checked node/mode traces. Source and protocol hashes were frozen before executing the first seed and verified after the third. No sealed confirmation, full language model training, BPD comparison, or Aleph promotion.

## Results

Three paired initialization/minibatch seeds (307, 311, 313); 64 held-out roots per depth, reused across the three seeds. Each pair contains two histories with the same current node, opposite modes and distinct verified terminal nodes. Depth denotes history prefix length, followed by a shared two-action suffix. Train on prefix lengths 4/6. Evaluation families were selected using exact reachability without model scores: depth 6 has ((2,2,2,2),(2,2,2,2)); depth 10 has ((2,2,2,2),(2,2,4)). Both are absent from training. The two panels differ in both depth and graph structure, so they do not isolate a pure length effect.

| Architecture / objective | Paired correct, d6 /192 | Paired correct, d10 /192 | Branch correct, d6 /384 | Branch correct, d10 /384 | Mode correct, d6 /384 | Mode correct, d10 /384 |
|---|---:|---:|---:|---:|---:|---:|
| Factorized / terminal |192|192|384|384|384|384|
| Factorized / joint |192|192|384|384|384|384|
| Factorized / local gates |192|192|384|384|384|384|
| GRU / terminal |0|1|101|92|193|192|
| GRU / node |8|1|129|97|191|192|
| GRU / joint |8|0|116|85|189|193|
| GRU / soft teacher |11|5|130|105|197|192|

Factorized model: 16 trainable parameters, 128 optimizer updates per fit. Generic graph GRU: 5,594 trainable parameters, 256 updates per fit. The structured carrier and known starting mode are architectural priors. Thus the architecture comparison is neither parameter- nor compute-matched, while the student arms share initialization, minibatches, update counts and parameter count; the soft teacher adds forward work. Total recorded fitting/evaluation time across 21 fits: 22.7431 s, excluding data preparation and startup; zero paid API calls. Both binary argmax tables equal XOR on all eight input rows in all nine factorized fits. All factorized prefix joint predictions and whole-state donor swap targets were correct at each depth. The GRU mode readout remains near 50%; the modest numerical edge of soft distillation does not establish reliable mode acquisition. The full-state swap merely reproduces the donor under the common suffix by determinism; selective mode intervention with matched-dose controls is still needed to establish localization. No significance or seed-generalization claim is made.

## Mechanism and exact consequence

Let p(n,m) be a joint distribution over graph nodes and mode. One transport step first routes each mode's mass through a learned binary relation table R(a,m), then applies a learned mode table T(m,mark(destination)). The true transition is n'=P_(a XOR m)(n), m'=m XOR mark(n'). The logits of R and T are learned without hardcoding XOR. If both argmax tables match the truth table, replacing the soft tables by their discrete argmax defines the exact finite-world transition for every input state and action. Induction on history length establishes correctness of that hard-table recurrence for any sequence and any two supplied permutations and binary marks under the same semantics. This statement is conditional on the exact tables, not a theorem that soft probabilities stay accurate at arbitrary depth or that a generic transformer will learn the mechanism. This run checked the argmax tables; it did not execute a separate exhaustive hard-compiled recurrence or Lean proof.

The loss surface is now probed with an architecture that already exposes the appropriate state and transition slots. Terminal labels suffice for the small structured model. More informative supervision by itself does not yield a robust generic recurrent mechanism at the tested budget. The next test should distill local transitions into a generic block using a length curriculum, independent rollout and intervention tests, and matched total compute. Keep direct transport as the starting control and reserve rectified schedules for subsequent comparisons. Measure whether the student can preserve distinctions under future query families, rather than merely decode the mode on known states.

## Reproduction

From `research/dom_rlt/04` on the follow-up branch (the archived corpus is in `../history/followup/`):

```sh
sha256sum -c frozen_design.sha256
for s in 307 311 313; do
  python run.py --corpus ../history/followup/train_pairs.jsonl --seed "$s" --out "replay-$s"
done
python verify_receipt.py
```

Requires CPU PyTorch; original run used torch 2.10.0+cpu with a single torch math thread and deterministic algorithms. `results.json` includes the 21 initial/final records, seeds, timings, table entries and hashes. The verifier audits archived records, not an independent fit replay. Hosted CI has not yet been run.
