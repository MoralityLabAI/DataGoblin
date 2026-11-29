# BPD-INFER-04 / FG-X5.6: optimize accepted prefix utility

Stacked on FG-X5.5 (#159), reusing the same native Q4 temporal verifier and
trained periodic fixture. Neural marginal-offset argmax and the existing
modal context path need not maximize accepted speculative work. For a
candidate path s of length L and conditional future Y, the number A of
accepted guesses satisfies

    E[A | s] = sum_{j=1}^L P(Y[:j] = s[:j]).

In a fit-root trie, every node's count is the empirical mass of its prefix.
For fixed L, maximize the sum of counts along a length-L path. A single
bottom-up or depth-ordered pass obtains the optimal empirical path at each
length. This is exact under the empirical distribution and a path-independent
tariff at that length, not an OOD or full runtime guarantee. The proof is
the tail-sum identity for nonnegative integer A; the maximization enumerates
the supported trie paths and adds each node's parent score. Unsupported
continuations have zero additional mass.

Concrete witness: six paths (0,j), j=0..5 each with count 1, versus (1,8)
with count 4. Modal first token 0 has probability .6. Its best two-token
path yields expected .7 accepted guesses. Path (1,8) yields .8. The
optimal first-token path for L=1 is still 0. Therefore compute and store
length-specific paths rather than truncate the longest optimal proposal.

## Tournament

The same fit windows and contexts produce modal and prefix-optimal
tables at lengths 1/2/4/8. Both use identical minimum support, calibration
roots, per-order/length shrinkage, causal lookup alternative, measured
verifier tariff, serial fallback, and actual native timing. Keep every
existing FG-X5.5 arm for comparison. The new pair isolates proposal
objective from controller differences. Runtime reads only committed
history and the target's known current token. No future labels are used.
All output parity gates remain mandatory. Test root bootstrap and
per-family results come from the existing runner.

    python -m pytest Agonist/cpu_runner/test_fg_x5_prefix.py
    python -m Agonist.cpu_runner.fg_x5_context --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/prefix-fixture.json

Run the same context CLI with immutable native checkpoints and predeclared
tokenized panels. Fit-window distributions and accepted-prefix objective
are empirical. Sparse contexts, state-dependent costs, and proposal
overhead can defeat the gain. Native real-weight availability remains
blocked in prior hosted checks. This commit does not claim a trained BPD
neural-head improvement or change deployed decoding.

Next neural variant: score multiple coherent candidate prefixes using a
frontier-conditioned prefix survival model, train on fit roots and choose
lengths on cal. Compare to this cheap untapped control before paying
frontier copy and projection overhead.
