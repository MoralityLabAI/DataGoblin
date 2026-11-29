# FG-X5.7: frontier-conditioned prefix utility reranking

The FG-X5.6 receipt at 2b26e093abeb39d794fd97eca73ce40f69f8fd11
([CI](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46271136407))
had 540/540 exact greedy comparisons and 8 unit tests passing. Modal and
optimal prefix arms each accepted 1022/1454 guesses, with 0.8873x and 0.8791x
end-to-end speed. The adaptive control achieved 0.9896x in that run.
The prior 1.247x adaptive result is from a separate run and should not be
used as its matched baseline. The constructed optimal-prefix proof still
holds; empirical transfer is a separate question.

## New experiment

A candidate bank retains the three best coherent empirical paths per
context and length. Candidate tables for fit examples leave out the entire
current root. The deployment table uses all fit roots. Candidate labels
are the actual contiguous accepted-prefix lengths. A bounded positional
token hash describes each path; all arms share this feature and empirical
path prior, support, source and length. Compact frontier arms add rank-four
projected recurrent delta features and their interactions with the candidate
path code. Supervised SVD uses fit-root future hashes, with PCA, random
and shuffled-target-basis controls at the same rank. This is a learned
linear BPD-style proxy, not a causal BPD decomposition or a full hidden
state quotient.

The compact ranker is a ridge regressor of accepted count, clipped to
the proposal length. Choose candidate and length by estimated committed
rows per verifier tariff. Cal roots select conservative threshold by
replaying accepted-prefix advancement; measured proposal overhead is
charged in calibration. Tapped serial, tapped context-only and untapped
context-only isolate the extra frontier overhead. The ordinary fused
native target and existing adaptive/optimal/modal controls remain in the
same tournament. All arms use the same quantized target and held roots;
all proposal computation is timed. Every accepted prefix is verified
by the target, and the reranker consumes only the final accepted frontier.

The fixture retains the existing trained periodic laws; it may not
contain enough latent ambiguity to demonstrate a gain. The unit test
provides a controlled identical-context hidden-coordinate witness. The
native test reports all outcomes, including fallback and parity failure.
Calibration replay is a cost estimate, not measured adaptive latency.
No claim of real checkpoint or production speedup.

    python -m pytest Agonist/cpu_runner/test_fg_x5_rerank.py
    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/rerank.json

Use the same CLI with the existing source-bound checkpoint and predeclared
tokenized panel on the local CPU host. No GPU, no paid calls, no service
change. Native access in earlier hosted workflows was blocked.

## FG-X5.8: explicit delayed-cue target fixture

The first FG-X5.7 hosted attempt stopped at a Ruff import-order error; this
revision applies the exact suggested import order and guards optional Torch
tests. It also adds a separate trained carry fixture. The prompt contains
one of two visible cue IDs, followed by eleven shared tokens. The known
next token completes a twelve-token common suffix, and the subsequent
eight-token answer differs by cue. The answer law then repeats after the
common sequence. Before the first branch, context order <=8 cannot recover
the mode from the suffix or from a prior answer in the request. Full history
still contains the cue, so a cue-aware cheap control is included; this is
not an information-theoretic advantage over every text-only method.

300 AdamW updates train the actual width-64 24-visit target. The first
branch is upweighted; both modes are balanced in each minibatch. The held
panel has 24 fit, 16 calibration and 24 test prompts, disjoint token histories
and independent nuisance draws. The first-branch competence gate is 80%,
with a separate >=80% whole-continuation accuracy requirement. Keep results
if the gate fails, but avoid interpreting speed as competence. Report the
first decision independently of later repetitive outputs: identical full-
length candidate sets, accepted counts, and candidate oracle ceiling. This
isolates predictive geometry from calibration threshold and verifier speed.
The cue-aware control fits actual target continuations on fit roots only
and looks up the visible cue at runtime. All full runtime arms retain greedy
parity checks, and no external checkpoint is required for this fixture.

    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --fixture-kind carry --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/carry.json
