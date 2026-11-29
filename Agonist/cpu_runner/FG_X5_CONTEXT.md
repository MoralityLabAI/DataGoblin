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


## FG-X5.4 result and FG-X5.5 extension

Pinned first result: ab6c9bf590ecd97f419484633e32067734bc8b63,
[CI 46270144876](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46270144876).
27 held roots, 2 repeats, 6 arms, 324/324 parity. Target accuracy
100%, 85.65%, 83.33% (cycle, ambiguous2, ambiguous3).
Adaptive: 1,032/1,126 accepted (91.65%), 1.2063x end-to-end
vs ordinary, paired bootstrap 95% [1.1119,1.3359].
Lookup 1.0977x, fixed context .9153x, token-only .9855x.
Ambiguous3 adaptive 324/358 vs fixed 286/908, 1.1453x vs .5986x.
Tiny fixture only.

FG-X5.5 adds source- and key-local prefix survival estimates for all
four context orders, and a separately reset per-request online policy.
Expected committed rows = 1 + sum of prefix survival probabilities;
divide by measured verification time and compare with serial.
A fixed conservative Beta prior and fixed shrinkage weights were chosen
before running this extension. They have not been optimized.
Online evidence is obtained only from the committed history plus the
known target next token at the next callback. A mismatch rules out
all longer prefixes. Unobserved partial proposals wait for evidence.
The original adaptive policy is retained as matched control.
The policy receives no baseline reference, and state resets every
request and repeat. Final feedback is recorded from the arm's own output.
Tests cover rejection censoring, no future feedback, reset, and all orders.
All proposal time is charged. Local and online policies may lose on
Python overhead; no improvement claim before the new run completes.


## FG-X5.5 result and FG-X5.6 compiled policy

[CI 46270734258](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46270734258)
at b8e91fcea74f2a56dfa04ac28b438ff0a050e20a: 5 unit tests,
432/432 output parity. Native trained Q4 fixture, 27 held roots.
Adaptive 1020/1084 accepts (94.10%), 1.2471x vs serial; local and
online 1022/1084 (94.28%), 1.2218x and 1.2216x respectively.
Total draft times 3.664, 8.310 and 9.442 ms. Local calibration
and feedback did not beat the cheaper adaptive policy. Target
competence 100%, 85.65%, 87.96%; the same seeded training on
another hosted CPU yielded different floating-point trajectories.
Within-run comparisons use identical weights.

FG-X5.6 precomputes all static score curves and source-only
fallbacks once per calibration artifact. The exact online score
curve is computed with the same arithmetic and accumulation order
as before, at most once per source/key version in each request.
Every verified update invalidates that source's cached versions.
Static tables are shared read-only; per-request caches are isolated.
Compile time and cache hits/misses are recorded separately; compile
time is excluded from per-request TPS as one-time fit/calibration
work. The new policy must reproduce source and length accounting of
the uncompiled arms, with independent exact score/decision replay
tests. All online proposal compute remains charged. No quality or
speed claim until the campaign returns; production remains untouched.


## FG-X5.6 results and FG-X5.7 compact Rust transaction

[CI 46275123335](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46275123335)
at 69fa9b2ce054dfb2e75b2130dc829938e5495468: 6 tests, 540/540
greedy parity, both compiled accounting gates true. Local draft cost
14.444 -> 8.432 ms, online 16.666 -> 11.687 ms; compilation 1.078 ms.
Original adaptive .993x, compiled local .987x, compiled online .985x
end-to-end vs ordinary. No net speedup on this runner. Target competence
100%, 85.19%, 83.80%; all arms share weights within run. Host variation
precludes interpreting cross-run TPS as improvements.

FG-X5.7 adds a compact native greedy transaction for multi-token suffixes:
the original exact suffix operation writes into reusable caller workspace;
Rust scans all rows with the same finite check and first-index argmax
semantics, commits the contiguous matching prefix, truncates rejected
positions, and returns (committed length, next token). No full logit
tensor is constructed or scanned by Python on this path. The lm-head
arithmetic and logits workspace size remain unchanged; no claimed fused
readout or memory savings in the model itself. Single-token execution
continues using the original native path, and shadow auditing remains a
separate control. Nonfinite logits roll back the whole transaction.
Test both FP32 and Q4, rejection positions, workspace reuse and suffix
replay. Three matched compact policy arms require identical accounting
and greedy IDs. All native verification time is charged. Production
defaults and existing suffix/frontier ABI are unchanged.
