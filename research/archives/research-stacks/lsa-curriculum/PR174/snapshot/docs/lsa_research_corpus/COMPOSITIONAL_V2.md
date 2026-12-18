# LSA compositional research corpus v2

The independent v1 generation and frozen Aleph tokenizer measurement both passed in [run 46272359789](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46272359789). V1 has 6,144 train records and 1,424,998 measured training tokens; development and OOD remain evaluation-only. V2 introduces six new exercise families instead of repeating v1 roots or multiplying its elementary templates.

| Family | Work performed |
|---|---|
| dispatch | Expand bounded LSA words, resolve physical sharing, count parameters and gradient/key-slot costs |
| attachment | Check gradient-visible loss sites and compute exact intermediate target alignment |
| factorial | Decompose paired architecture/recipe results into main effects and interaction; apply stated gates |
| portfolio | Optimize sequential experimental choices under CPU and RAM bounds |
| forecast_revision | Compare proper scores over multiple observations and apply a stated dominance rule |
| matched_design | Identify matched intervention comparisons and exclude confounded or unmatched trials |

All payloads are newly generated using synthetic integer/rational inputs; no Fable records or actual empirical campaign targets enter the labels. The solver cross-checks dispatch expansion against the bounded WR01 parser, portfolio optimization against exhaustive enumeration, score arithmetic against integer-count expressions, and matched comparisons against pair enumeration. The factorial decomposition and trace-site arithmetic have explicit invariants.

Default registered build: 12,288 training roots (2,048 per family), 768 development and 768 OOD roots. The six family namespaces are disjoint from v1. Evaluation splits vary structural complexity; exact prompt/root deduplication does not establish semantic or unseen-family novelty. The work remains template-based and should be assessed for diversity before further scale-up. Synthetic exercise answers are deterministic exact computations, not experimental predictions.

    python -m pytest tests/test_lsa_compositional_corpus.py -q
    python -m datagoblin.training_gym.lsa_compositional_corpus --out runs/lsa_compositional_v2
    python -m datagoblin.training_gym.lsa_compositional_corpus --out runs/lsa_compositional_v2 --verify-only --tokenizer-path /path/to/tokenizer.json --report runs/lsa_compositional_v2/token_accounting.json

The hosted workflow requires the exact Aleph tokenizer bytes (vocabulary 49,152; SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c), and measures prompt + explanation + canonical answer without special tokens or packing. Report training tokens separately; no evaluation rows count toward the 20M target.

All records remain pending independent review. No automatic training admission, provider calls or changes to live Aleph.
