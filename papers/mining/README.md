# Greedy data mining and cognitive synergy

Research intake, 2026-12-03. Scope: pattern discovery, feature construction, evidence acquisition and training-data selection for DataGoblin. These are annotated references and candidate upstream implementations; no third-party source or full-text paper is vendored here. Repository links are discovery pointers, not pinned or license-cleared dependencies.

## Goertzel lineage

| Source | Research relevance |
| --- | --- |
| [The Structure of Intelligence (1993), induction chapter](https://goertzel.org/books/intel/chapter_five.html) | Compression and inductive prediction. |
| [WebMind architecture (late 1990s)](https://www.goertzel.org/papers/webmind.html) | Distributed data mining, prediction and categorization through an evolving semantic network. Historical architecture, not a reproducible performance claim. |
| [Digital Intuition excerpts (2001)](https://goertzel.org/books/DIExcerpts.htm) | WebMind engineering history, specialized evolutionary search and modular cognition. |
| [Intelligence, Mind and Self-Modification (2002)](https://www.goertzel.org/papers/IntelligenceAndSelfModification.htm) | Pattern as a simpler generative description. |
| [Inferring Genetic Regulatory Patterns with Integrative AI, Part I](https://www.goertzel.org/papers/regnet1.htm) | Early BioMind/Novamente quantitative pattern discovery and predictive program search. |
| [OpenCogPrime Wikibook snapshot (2008), p.151](https://opencog.org/pub/OpenCog_Prime_WikiBook_Snapshot.pdf#page=151) | Iterative greedy perceptual mining: add useful conjunctions back to a graph and reuse them as primitives. |
| [O'Neill et al., Pattern Mining for General Intelligence: The FISHGRAM Algorithm for Frequent and Interesting Subhypergraph Mining (2012)](https://agi-conference.org/2012/wp-content/uploads/2012/12/paper_39.pdf) | Greedy expansion of connected, reusable relational patterns in heterogeneous stores. |
| [CogPrime overview (2012)](https://goertzel.org/papers/CogPrime_Overview_Paper.pdf) | Search experience and inference patterns as priors for subsequent reasoning. |
| [Perception Processing for General Intelligence, Part II](https://goertzel.org/DeSTIN_OpenCog_paper_v1.pdf#page=5) | FISHGRAM, surprisingness-oriented SUSHIGRAM and complementary MOSES evolutionary program search. |
| [Geisweiller & Goertzel, An Inferential Approach to Mining Surprising Patterns in Hypergraphs (2019)](https://agi-conf.org/2019/wp-content/uploads/2019/07/paper_27.pdf) | Formal reasoning about expected support and surprisingness. |
| [Goertzel's selected papers archive](https://www.goertzel.org/papers/main.htm) | Primary source for further archival work, explicitly incomplete. |
| [OpenCog pattern miner documentation](https://www.wiki.opencog.org/w/Pattern_mining) | Greedy conjunction extension and interestingness; distinguish this implementation from earlier proposals. |

The useful architectural hypothesis is that cheap local mining produces new reusable predicates, while more expensive search can discover combinations with no attractive local precursor. A learned controller allocates resources between these operations based on verified utility. This is a DataGoblin research hypothesis, not a result attributed to Goertzel.

## Mathematical and algorithmic baselines

| Source | Use |
| --- | --- |
| [Nemhauser, Wolsey & Fisher (1978)](https://doi.org/10.1007/BF01588971) | Monotone submodular maximization under cardinality constraints; greedy approximation. |
| [Caruana & Freitag, Greedy Attribute Selection (1994)](https://dblp.org/rec/conf/icml/CaruanaF94.html) | Forward and backward feature selection. |
| [Agrawal & Srikant, Fast Algorithms for Mining Association Rules (1994)](https://www.vldb.org/conf/1994/P487.PDF) | Apriori, support-based pruning. |
| [Flockhart & Radcliffe, A Genetic Algorithm-Based Approach to Data Mining (1996)](https://cdn.aaai.org/KDD/1996/KDD96-052.pdf) | Evolutionary pattern search. |
| [Jim, Lai & Wüthrich, A Data Mining Algorithm Optimal for Single Rules (1997)](https://doi.org/10.1007/3-540-63792-3_26) | Exact rule-search comparison to greedy. |
| [gSpan (2002)](https://doi.org/10.1109/ICDM.2002.1184038) | Canonical frequent subgraph search. |
| [KRIMP (2011)](https://doi.org/10.1007/s10618-010-0202-x) | MDL pattern-set selection. |
| [SLIM (2012)](https://eda.rg.cispa.io/pubs/2012/slim-smets%2Cvreeken.pdf) | Greedy compression-driven candidate generation. |
| [Golovin & Krause, Adaptive Submodularity (2011)](https://arxiv.org/abs/1003.3967) | Guarantees for adaptive greedy given the required diminishing-return and monotonicity assumptions. |
| [Wei et al., Submodularity in Data Subset Selection and Active Learning (2015)](https://proceedings.mlr.press/v37/wei15.html) | Coverage and diversity in training subset selection. |
| [Ye et al., Near-Optimal Data Source Selection for Bayesian Learning (2021)](https://proceedings.mlr.press/v144/ye21a.html) | Minimum-cost evidence source selection. |
| [Borboudakis & Tsamardinos, Extending greedy feature selection algorithms to multiple solutions (2021)](https://doi.org/10.1007/s10618-020-00731-7) | Multiple equivalent explanations and redundancy. |
| [Robust Subgroup Discovery (2022)](https://arxiv.org/abs/2103.13686) | MDL-based robust subgroup lists; verify version before citation. |
| [DSIR](https://github.com/p-lambda/dsir) | Distribution-aware data selection. |
| [LESS](https://github.com/princeton-nlp/LESS) | Gradient-based downstream data utility proxy. |

Do not conflate support, compression, statistical surprise, causal effects, predictive improvement, or learning gain. Each is a separate measurable signal. The classical 1-1/e bound applies to normalized monotone submodular maximization with a cardinality constraint; it does not automatically extend to an arbitrary cost ratio or synergistic objective.

## Candidate repositories

- [opencog/miner](https://github.com/opencog/miner): native pattern miner.
- [opencog/atomspace](https://github.com/opencog/atomspace): typed hypergraph representation.
- [opencog/moses](https://github.com/opencog/moses), [opencog/asmoses](https://github.com/opencog/asmoses): evolutionary program learning.
- [trueagi-io/hyperon-miner](https://github.com/trueagi-io/hyperon-miner), [iCog-Labs-Dev/hyperon-miner](https://github.com/iCog-Labs-Dev/hyperon-miner): MeTTa-era mining candidates.
- [iCog-Labs-Dev/metta-moses](https://github.com/iCog-Labs-Dev/metta-moses), [iCog-Labs-Dev/moses-optimization-algorithms](https://github.com/iCog-Labs-Dev/moses-optimization-algorithms): global-search candidates.
- [rejuve-bio/neural-subgraph-matcher-miner](https://github.com/rejuve-bio/neural-subgraph-matcher-miner): neural graph mining candidate.
- [iCog-Labs-Dev/conceptBlending](https://github.com/iCog-Labs-Dev/conceptBlending): concept composition candidate.
- [SPMF](https://www.philippe-fournier-viger.com/spmf/): broad pattern-mining reference suite; [GitHub candidate](https://github.com/philfv9/spmf-software).
- [holderlb/Subdue](https://github.com/holderlb/Subdue): graph compression.
- [betterenvi/gSpan](https://github.com/betterenvi/gSpan): frequent subgraphs.
- [flemmerich/pysubgroup](https://github.com/flemmerich/pysubgroup): subgroup discovery.
- [jmschrei/apricot](https://github.com/jmschrei/apricot): submodular selection.
- [alon-albalak/data-selection-survey](https://github.com/alon-albalak/data-selection-survey): secondary bibliography.

Before corpus ingestion: resolve canonical URL and exact version, fetch only authorized material, record content hash, authorship, license or permission basis, document boundaries and dedup lineage; quarantine unresolved sources. Separate research notes from train-eligible prose. No licenses are asserted in this intake.

## Next experiment

See GDM-01.md for a finite, independently checkable benchmark of greedy and lookahead data acquisition. The central test is whether greedy discovery suffers systematically when evidence is complementary and whether a bounded search controller can recover without paying full exhaustive-search cost.

[RTA-03](RTA-03.md) extends this line with exact finite model-adequacy decisions, Lean certificates, typed predicate mining, and matched-token and learned-allocation pilots.
