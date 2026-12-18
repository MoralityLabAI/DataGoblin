# ISP-01 source intake

Eight editorial examples turn the published operator arguments into questions about
research methods. They belong to the single training family
`isp01-invariant-subspaces`. Each response carries its assumptions and an evidence
label into the JSONL export.

## Source trail

| Source | Version inspected | Scope |
| --- | --- | --- |
| [Anthropic paper](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex) | `6bb031d7ecd6f25331359cd20e5d4333f389da9b` | Paper, statement, deviations, comparator configuration and the finite-step Lean sources |
| [OpenAI manuscript](https://github.com/openai/math/blob/3344da59991ed94f9ba711217b29c1d760badfa6/preprints/Backward-intertwiners-and-a-transitive-commutant-September-27-2026/README.md) | `3344da59991ed94f9ba711217b29c1d760badfa6` | Introduction, weighted-translation criterion and structural consequences |
| [Ying Xie survey](https://arxiv.org/html/2610.17090v1) | `arXiv:2610.17090v1` | Abstract and section 9.4.3 |

The [source manifest](source_manifest.json) records the Git blob hashes and SHA-256
of the retrieved UTF-8 source bytes. Each Git blob hash was recomputed from those
bytes. Xie's versioned HTML was read through web retrieval, so its entry specifies
that raw response bytes were unavailable for hashing. Anthropic and OpenAI publish
the inspected repository sources under Apache-2.0; the Xie page displays CC-BY-4.0.
The examples use original paraphrases, and the source files remain at their URLs.

Anthropic attributes the reading of Xie's survey to 5 November 2026 and dates the
proof to 14 November. That chronology retains the `author_reported` label. It
supplies an attributed account of reuse; the reading event has no independent
execution trace in this intake.

## Evidence scope

| Label | Meaning in these records |
| --- | --- |
| `author_reported` | A named source describes the event |
| `source_statement_inspected` | The relevant statement or proof text was read |
| `derived_finite_model` | An elementary argument is supplied for the stated finite toy model |
| `proposal` | A study has been designed and its outcome remains unmeasured |

The [upstream verification job](https://github.com/anthropics/formal-math/actions/runs/46938503872/job/143666838606)
at the Anthropic commit reports successful build and comparator steps. This intake
records that hosted result. Any local finite certificates carry the scope of the
finite statements they check. Full upstream proof replay has a separate status in
the manifest.

The OpenAI source proves a power bound for its own operator. A claim about the
spectrum of the Anthropic limit requires its own argument. The finite gym's audit
is in [MATH_AUDIT.md](../../../research/isp01/MATH_AUDIT.md).

## Export

From the repository root:

```bash
python -m research.isp01.intake
python -m research.isp01.intake --output /tmp/isp01-taste.train.jsonl
```

The first command validates the editorial bundle and prints its content hash.
The export sorts records by ID and preserves source URLs, evidence labels, and
scope in each record's metadata. An existing identical export can be reused;
a differing export requires a new filename. Generated JSONL stays outside the
committed tree.

All examples remain in `train_only`, with the source family as the split key.
Evaluation after this intake should reserve new instance families and account for
the learner's access to the published method. The exporter rejects a request to
relabel these source-derived examples as held out. The intake has produced no
measurement of student improvement.
