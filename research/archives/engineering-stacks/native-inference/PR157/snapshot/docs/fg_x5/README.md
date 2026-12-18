# FG-X5 / BPD-INFER-02: parallel continuation drafting

Stacked on BPD-INFER-01 (#147). CPU-only prototype; all target weights and
logical per-visit caches stay unchanged. Previous backend's shallow drafter
is autoregressive inside its proposal loop. This experiment instead predicts
four future token positions in one readout of the already-computed first
and second core-pass frontier. No extra shallow traversal, no target cache
promotion. The next token is known from the full target; guesses start
one token later. This is a continuation-head variant inspired by Floodgates,
not a reproduction of its mask-token LoRA architecture.

## Five tracks and controls

* BPD: conditional acceptance from recurrence-delta geometry and proposal
  score margins vs score-only and shuffled geometry. The support is fit
  to future token labels on independent roots; call it BPD-inspired until
  causal intervention and native BPD basis transfer are measured.
* Compactification: rank-r supervised continuation subspace vs matched
  PCA, random, shuffled and full-state heads. Candidate shortlist limited
  to 128 train-only tokens; all out-of-list labels remain misses. Direct
  prediction only, no closed compressed recurrence or target KV reduction.
* FUSE: one contiguous projected multi-offset readout vs separate offset
  projections, measuring draft, target, rollback and total times. Dense
  target arithmetic unchanged; no backward-only FUSE credit. This is a
  packed head micro-optimization, not yet a fused recurrent core kernel.
* RLT: fit a finite-horizon Bellman cost-to-go on disjoint calibration
  traces with actual median verifier costs and compare to acceptance
  ratio policy. Finite horizon and approximate cost model: a fitted RLT
  proxy, not online RL. Future labels are prohibited during deployment.
* Native CPU: companion CPU-LOOP-04 bridge to the Rust suffix verifier;
  this parent lacks PR #153's runtime. Keep its native Q4 results separate
  from the PyTorch fixture and from unverified hidden-tap integration.

## Execute

    python -m Agonist.bpd_infer.fg_x5 --out /tmp/fg-x5.json

Fixture: deterministic random-weight width 32 target, 10/5/5 fit/cal/test
roots. It qualifies plumbing, not language competence. Native operation:

    python -m Agonist.bpd_infer.fg_x5 --checkpoint /path/model.safetensors --sha256 HASH --prompts panel.jsonl --steps 32 --repeats 3 --out runs/fg-x5/native.json

Each panel row is {"root":"unique-family-root","split":"fit|cal|test","ids":[1,2,3]}.
Use real tokenized research, prose, structured text, math and code prompts;
assign related variants to the same split before fitting, pin tokenizer and
panel hashes externally. Use immutable 100M then later competent checkpoints.
The CPU fixture does not preempt GPU training.

The fixed target is K=2; each suffix is verified at all positions. Commit
only the contiguous verified prefix and crop the target cache on rejection.
Compare every output to independent ordinary serial greedy. Chunked FP32/BF16
rounding can differ from tokenwise kernels, so identity is an empirical gate,
and sampled decoding remains out of scope. Report zero-guess controls,
drafted/accepted counts, target calls/rows, prefill, decoder, proposal and
rollback times. Promotion requires 100% held-root parity and a paired
end-to-end speedup (against ordinary as well as tapped serial, fixed head
and repetition/AFG controls) on each checkpoint. Add root-level bootstrap,
multiple seeds, tokenizer custody and calibration resource ledgers before
a scientific or deployment claim. Any missing native arm remains blocked.

No checkpoints, credentials, paid endpoints or deployment settings changed.
