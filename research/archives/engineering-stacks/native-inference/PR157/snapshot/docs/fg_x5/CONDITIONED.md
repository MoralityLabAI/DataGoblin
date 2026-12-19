# FG-X5.2: known-token conditioned parallel drafting

At every round the exact target already supplies its next greedy ID. The
continuation head now receives that ID as a fit-only categorical feature
with an explicit unknown bucket; only the following H=4 positions are
predicted. No evaluation gold or rejected frontier is used. The previous
unconditioned heads remain controls. Add direct known-token repetition,
token-only, shuffled-conditioning, compact conditioned, score-only,
geometry and fitted Bellman adaptive arms. Calibrate costs separately.
Shuffling here is a fit-time control, not a runtime randomized policy.

The native runner adds a bounded 120-update actual width-64 Aleph training
fixture on cyclic sequences with fresh nuisance prefixes, then packs its
weights in Q4 and measures held-root token accuracy against the cycle rule.
The training law is intentionally simple and shared across splits; results
show only competent-fixture behavior. The real checkpoint remains mandatory.
Use the same immutable checkpoint and tokenizer across arms and keep all
failed rows. Initial fixture measurements used one repeat; trained fixture
uses two. No GPU, paid inference, live pretraining, target changes or service
deployment.

## Run on existing host checkpoint

Use the existing verified SmolLM2 tokenizer and native export. The PR #151
qualification pins step 1179, 308.67M positions:
a4b9e997b934c2fbc6e929830dcf61aed01163cd35076c9127e6653c57de4afb.
The 100M export digest is
1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991.

    python -m Agonist.cpu_runner.fg_x5_native --checkpoint /path/step1179.safetensors --packed-cache /path/step1179-q4.alephp --sha256 a4b9e997b934c2fbc6e929830dcf61aed01163cd35076c9127e6653c57de4afb --prompts panel.jsonl --dtype q4 --threads 2 --steps 32 --repeats 3 --out runs/fg-x5/step1179.json

Tokenized panel format is documented in the prior spec. Use the panel generator
from the native branch, predeclare split assignments and retain the panel digest.
The bounded two-thread run avoids contending with active pretraining. If the
host is saturated, defer the run. Real results are not present in this checkout.
