# CI-12+ creative-induction tail gym

CPU-only finite Boolean-world laboratory for research operations that change representation, discover factor boundaries, and repair an inadequate abstraction. Python 3.10+, standard library only.

## Reproduce

From the repository root:

    python -m unittest discover -s research/creative_induction_tail -p 'test_*.py' -v
    python research/creative_induction_tail/gym.py --out /tmp/ci12_initial
    python research/creative_induction_tail/gym.py --followup --out /tmp/ci12_followup
    python research/creative_induction_tail/export_train.py /tmp/ci12_followup/train.jsonl /tmp/ci12_train_only

Keep the two confirmation files in evaluation custody. Use only the exporter's state as a model input; world_id, policy names outside state, targets and preferences are metadata/labels. The seed and filename guard is a convenience, not a security boundary.

## Scientific design

Seven environment families: structured motif, permuted factors, interacting bridge, chain, dense, linear and a reserved family with fifth-order interactions. The final family is absent from calibration. Worlds use n=12/16/20 and label prices 1/4. The canonical ANF term set is private to the evaluator during policy decisions. Exact recovery is equality of canonical coefficient sets. Unique paid observations are cached; every policy has 1,024 credits and a separate 200,000 counted-work cap. Source acquisition costs 16 credits.

Repair discovers a crossing interaction by the XOR mixed difference D(a,u,v)=f(a)^f(a^u)^f(a^v)^f(a^u^v). Telescoping subdivision isolates a pair and produces a four-observation witness. The partition solver interpolates component subcubes and merges witnessed components. Sparse residual repair instead minimizes a discrepancy support and interpolates a restricted subcube with a Mobius transform, keeping independently determined global coefficients. It can represent overlapping factors. Source and archive policies initialize from proposed layouts; the archive is fitted on exact calibration discoveries. The router fits public metadata buckets using exact recovery followed by cost and work.

## Results (local CPU)

Initial: 72 calibration worlds and 168 confirmation worlds, 7 arms. Hybrid factorization + ANF recovered 104/168 vs ANF 70/168. Every initial arm recovered 0/24 reserved fifth-order worlds.

The follow-up was designed after seeing that failure. Its 108 calibration and 168 fresh confirmation worlds are semantically disjoint from the initial campaign; 10 arms.

| Policy | Exact / 168 | Mean credits | Reserved / 24 |
| --- | ---: | ---: | ---: |
| ANF | 74 | 751.024 | 0 |
| Pair scan | 86 | 764.815 | 0 |
| Factor repair | 75 | 440.095 | 0 |
| Source repair | 91 | 684.845 | 0 |
| Hybrid | 105 | 641.351 | 0 |
| Archive | 83 | 713.679 | 0 |
| Sparse residual | 124 | 597.054 | 16 |
| Source residual | 124 | 560.226 | 14 |
| Factor residual | 126 | 555.762 | 9 |
| Router | 115 | 540.375 | 9 |

Sparse residual vs original hybrid: 31 paired wins, 12 losses, 125 ties (+11.31 pp; unadjusted paired world bootstrap 95% interval +3.57 to +18.45). Factor residual vs sparse residual: +1.19 pp, interval includes zero. The router underperforms the best fixed policy.

Both campaigns replayed with final source: 564,418 + 843,056 = 1,407,474 verified unique episode-level observations including archive-construction roots. Initial summary reproduced byte-for-byte. Five deterministic unit tests passed. Follow-up train-only export: 108 policy records, 972 candidate value labels, 9,761 operator demonstrations.

## Limits and custody

The environment is synthetic; source contents and charges are modeled. The grammar is bounded sparse Boolean algebra, so the discovered representation is not general open-ended program invention. Work counts selected operations rather than full wall time or FLOPs. Exact labels use known private target coefficients. A 48-probe challenge pass is a heuristic, not an exact completion proof. The in-process Python oracle is trusted-policy infrastructure, not isolation for untrusted code. Source verification and action choice replay share the original implementation, though the verifier independently checks scalar labels, witnesses and subcube coefficients. Archive fit and routing calibration are charged in the manifest but not target costs. No neural model was trained. Confirmation seeds are now public/reproducible: use fresh privately held worlds for future model qualification. The follow-up is exploratory, with multiple comparisons.

See AGENT_PROMPT.md for the integration and qualification handoff.
