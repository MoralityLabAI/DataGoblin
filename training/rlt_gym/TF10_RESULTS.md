# TF-10 public development results

Tested implementation: 83912448333d4f4bd0926a764272ee8670f5401a, draft PR #314.
Hosted run: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47943297409
Manifest artifact: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47943297409/artifacts/16115561534

The routing job passed Ruff, all five targeted tests, and two byte-identical fixture replays. Repository-wide check status at receipt publication: in progress.

| Measure | Result |
|---|---:|
| Train / calibration roots | 96 / 96 |
| Distinct terminal-marked directed topologies | 192 |
| Distinct terminal-marked weighted graphs | 192 |
| Cross-split topology overlap | 0 |
| Independent simple path checks | 1013 |
| Native reference passes | 192/192 |
| Candidate/control predicate agreements | 1336 |
| Rejections: optimal direct edge / single path / no cost contrast | 75 / 63 / 1 |
| Matched training slots per arm per epoch | 27 |
| Singleton training roots | 39 |
| Shared / different roots per arm | 22 / 5 |
| Nonpadding byte-fixture tokens per arm, two epochs | 62764 |
| Supervised byte-fixture tokens per arm, two epochs | 3870 |
| Mean nearest unweighted canonical Hamming distance, uniform | 725/96 |
| Mean nearest unweighted canonical Hamming distance, novelty | 89/12 |
| Worst nearest Hamming distance, both | 14 |
| Mean nearest independently canonicalized weighted L1, uniform | 10397/96 |
| Mean nearest independently canonicalized weighted L1, novelty | 1705/16 |
| Worst nearest weighted L1, both | 194 |
| Selector distance comparisons | 853 |

Topology coverage improved by 13/725 (1.7931%); secondary weighted coverage improved by 167/10397 (1.6062%). These are descriptive pool coverage metrics, not learning gains. The arms share 22/27 selected roots and only five differ per arm. Exact prompt/response length strata exclude 39 singleton roots, limiting the curriculum contrast. TF-09's 17.31% improvement was on a different finite graph distribution and is not directly comparable.

The deterministic fewest-hop control ignoring weights scored 63/96 train and 66/96 calibration. All minimum-hop paths were strictly suboptimal in 22 train and 18 calibration roots. Regret sums were 278 and 309 cost units, respectively. Multiple optima occurred in four train and five calibration roots. The separate local standalone generator reproduced all root counts, rejection tallies, path counts and baseline diagnostics. A standalone exhaustive four-vertex directed graph census found 2112 terminal-preserving classes among 4096 labeled graphs, consistent with Burnside's lemma (4096+128)/2. Full local checkout was unavailable due to DNS resolution failure; native tests ran on hosted CI.

## Reproduce

From a clean checkout of the tested implementation:

    python -m pip install -e '.[dev]'
    python -m pytest -q tests/unit/test_tf10_routing.py
    python -m datagoblin.training_gym.rlt_gym.tf10_routing --fixture --out runs/tf10/fixture

Source SHA-256:

- `tasks.py`: `7f72f3d6c8ad5249197e47187db85b82dea07b91b87e5f9fcc6377127af1d443`
- `tf08_budget.py`: `b11445306151169268347ed7a39c3bb358de17b2d81eff0f3df13aad402d0d0f`
- `tf09_topology.py`: `421b23ec0a1501926d87a9923ccf2c99a4477e6969392e4262f5a66cef4484b2`
- `tf10_routing.py`: `8179ecaa4c637a5a2ebdabf2293ac930c3c153354814391606cd7e36233fee43`

Deterministic fixture file SHA-256:

- `calibration.public.jsonl`: `479c29a2878005e27c0e897e94eb08e731bedbc36e314fff1c2a53f9df0e2ae7`
- `calibration.verifier.jsonl`: `cb6bce35debafe462868f6d6b29091598ddd24c212d8321401c0146063118a5d`
- `novelty.candidates.jsonl`: `35b70e07282a1c8f3ba1a0132621016223256831db176507be78567b01ddc1d9`
- `oracle_audit.jsonl`: `6777b2069c9a829a930708626e50448195654ff1efe9d5d2398479597e0de32e`
- `schedule.json`: `c14bf9287ae3beff150215331fc02eae6597c587b303bdbded84e9646052b560`
- `uniform.candidates.jsonl`: `8c518df2a82864c4104fe6edd82cc0434489bfc36d117b7f9b3beb1a14b08ead`

## Interpretation and next gate

STAGING_COVERAGE_OK is an engineering result only. Seven-vertex bounds, strong connectivity, planted cycle, positive weights and rejection filters are design choices. The custody key controls within-pool graph isomorphism with terminal roles, not statistical independence or cross-family transfer. Canonical adjacency Hamming and L1 metrics do not minimize edit distance across relabelings.

TF-11 should isolate token-shape fragmentation before additional learning experiments: test an explicit compact, fixed-width public graph representation with an exact round-trip decoder; preserve native verifier semantics, topology custody, and response-only labels. Compare coverage and matched-slot retention to TF-10 under a preregistered representation budget. Test actual local tokenizer and trainer parity only with operator-authorized inputs. No checkpoint, live corpus, protected split or paid inference was accessed.
