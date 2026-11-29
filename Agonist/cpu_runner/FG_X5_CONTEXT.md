# FG-X5.4: cheap contextual proposal and adaptive speculation

FG-X5.3 trained-cycle result at 1303f28035f78add8dac72e0dccd8bae01d833a3:
[CI 46268193301](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46268193301).
120 target optimizer updates, cycle accuracy 100%, all 352 trained-fixture
output comparisons matched ordinary greedy. Untapped token-only head
192/192 accepted and 1.307x end-to-end speed, lookup 1.188x,
tapped token-only 1.150x, full-state head 1.119x. Tiny predictable
fixture only. Prior real-weight access job skipped inference.

New experiment keeps the exact Rust target unchanged and learns a
bounded context table from frozen target trajectories on fit roots.
The longest supported 1–4 token context indexes a prefix-consistent
modal continuation of up to eight tokens. The table supports a
token-only matched control, fixed context, causal prompt lookup,
repeat, and an adaptive hybrid that chooses source and length using
calibration-root prefix acceptance and measured verifier tariff.
No hidden-state copying, additional model traversal or GPU. Calibration
counts include rejected prefixes, and a weak four-observation prior
discourages sparse high estimates. Runtime sees only committed history
plus the exact current target token. Length zero remains available.
This is an empirical acceptance/cost policy, not a causal BPD claim.
Timing includes prefill, Python proposal and target verification.
Ordinary fused decoding is the primary baseline; each arm is compared
with independently generated exact output. Root bootstrap intervals
are diagnostic for the finite test panel; no cross-host claim.

The trained width-64 fixture deliberately mixes three families:
unambiguous 8-cycle, shared marker needing two-token context, and
repeated shared marker needing three-token context. 180 actual
AdamW updates; independent nuisance prefixes in fit/cal/test.
27 held roots span context lengths 8,24,64 plus four nuisance tokens.
Training covers shorter contexts and the same transition laws;
long context extrapolation may fail. Retain each competence failure,
with a declared >=80% per-family diagnostic gate before interpreting
draft efficacy. This is a predictable synthetic law, not general language.
No changes to production server or target precision.

    python -m Agonist.cpu_runner.fg_x5_context --out runs/fg-x5/context-fixture.json

Real host (same panel, immutable digest, CPU only):

    python -m Agonist.cpu_runner.fg_x5_context --checkpoint /path/step1179.safetensors --packed-cache /path/step1179-q4.alephp --sha256 a4b9e997b934c2fbc6e929830dcf61aed01163cd35076c9127e6653c57de4afb --prompts panel.jsonl --dtype q4 --threads 2 --steps 32 --repeats 3 --out runs/fg-x5/context-step1179.json

The host must have the checkpoint and enough RAM. Keep this separate
from any active training. No real checkpoint result is claimed.
