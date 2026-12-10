# Evidence ledger: synthetic-token valuation

Reading snapshot, 29 November 2026. All works and benchmark leads from the preceding review are indexed here. Links are intended to identify sources; only entries marked R were rechecked against a primary-source abstract during this repository update. Other entries are inherited reading leads (L) and need paper-level verification before quantitative claims or corpus admission. P = pretraining/continual pretraining; S = supervised post-training; Rw = reward/RL; M = mechanism; E = evaluation; T = theory/data selection. Evidence applies to the setting in the study, not automatically to Baby Goblin.

## A. Synthetic pretraining and diversity

| Source | Stage | Status | What to extract / boundary |
| --- | --- | --- | --- |
| [Demystifying Synthetic Data in LLM Pre-training](https://aclanthology.org/2025.emnlp-main.544/) (2025; [preprint](https://arxiv.org/abs/2510.01631)) | P | R | Over 1,000 runs; a mixture of one-third rephrased material with natural web text reaches comparable validation loss sooner at large budgets. Synthetic-only rephrasing is not faster in their protocol. |
| [How Can We Synthesize High-Quality Pretraining Data? FinePhrase](https://arxiv.org/abs/2604.13977) (2026) | P | R | Over 1T generated tokens in controlled experiments; structured rewrites and source mixture matter; increasing rewriting generator beyond 1B did not help in this setting. |
| [Cosmopedia](https://huggingface.co/blog/cosmopedia) (2024) | P | L | Educational text generation; topic/prompt diversity and source grounding. Dataset report. |
| [AI models collapse when trained on recursively generated data](https://doi.org/10.1038/s41586-024-07566-y) (2024) | P,T | L | Distribution tails can disappear under recursive replacement. |
| [Collapse or Thrive](https://proceedings.mlr.press/v267/kazdan25a.html) (2025) | P,T | R | Accumulating original and synthetic data contained divergence in tested settings; fixed-size subsampling can still degrade. |
| [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) (2023) | P | L | Educational data and code; examine selection and contamination controls. |
| [Phi-1.5: Textbooks Are All You Need II](https://arxiv.org/abs/2309.05463) (2023) | P | L | Educational synthetic data in a 1.3B model. |
| [TinyStories](https://arxiv.org/abs/2305.07759) (2023) | P | L | Controlled synthetic stories support coherent language at tiny scales; restricted world and vocabulary. |
| [Thinking Augmented Pre-training](https://arxiv.org/abs/2509.20186) (2025) | P | L | Explanatory thinking paired with source material; inspect data/compute equivalence. |
| [Synthetic pretraining for very small reasoning models](https://tufalabs.ai/research/enhancing-reasoning-small-language-models/) | P | L | Lab report on 0.8B mathematical pretraining; establish checkpoint and evaluation details. |
| [Procedural Pretraining](https://proceedings.mlr.press/v306/jiang26ap.html) ([preprint](https://arxiv.org/abs/2601.21725), 2026) | P,M | R | Abstract warm-up data for models up to 1.3B; Dyck recall 10% to 98% in a diagnostic, natural language/code/math reaching matched loss at 55/67/86% of baseline data in reported settings. Initialization and corpus effects require replication. |

## B. Trace length, outcomes, process supervision and failure

| Source | Stage | Status | What to extract / boundary |
| --- | --- | --- | --- |
| [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301) (2023) | S | L | Rationale-assisted small-model sample efficiency; compare task-specific setup. |
| [LIMO](https://arxiv.org/abs/2502.03387) (2025) | S | L | Small, highly selected reasoning set; relies on pretrained student. |
| [s1: Simple test-time scaling](https://simplescaling.github.io/) (2025) | S | L | Difficulty, quality and diversity in reasoning-example selection. |
| [OpenThoughts](https://arxiv.org/abs/2506.04178) (2025) | S | L | Controlled question sourcing, answer sampling and teacher selection. |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023/24) | Rw | L | Process vs outcome reward supervision; distinguish verifier training from next-token training. |
| [Revisiting Complete Reasoning Traces for Post-Training](https://aclanthology.org/2026.findings-emnlp.2211/) (2026) | S,Rw | R | Endpoint and truncated trajectory supervision retained benefits in tested pretrained models; missing steps may be inferable from prior knowledge. |
| [Reasoning Quality Emerges Early](https://proceedings.mlr.press/v306/jin26o.html) (2026) | S,T | L | Early reasoning-token loss as a selection signal; verify method before replication. |
| [Learning from Mistakes](https://aclanthology.org/2026.acl-long.1370/) (2026) | S | L | Failed trajectories as possible useful supervision; preserve correction labels. |
| [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702) (2023) | M,E | L | Explanations need causal checks; answer correctness does not validate the rationale. |
| [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388) (2023) | M,E | L | Further causal faithfulness controls. |
| [STaR](https://arxiv.org/abs/2203.14465) (2022) | S | L | Bootstrapped rationales with correct-answer filtering. |
| [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717) (2023) | S | L | Distinguish teacher style imitation from capability transfer. |

## C. Gameplay, world models, logic and self-play

| Source | Stage | Status | What to extract / boundary |
| --- | --- | --- | --- |
| [Othello-GPT](https://arxiv.org/abs/2210.13382) | M,P | L | Move prediction and latent board state; examine causal interventions. |
| [CheckersGPT](https://aclanthology.org/2024.acl-srw.48/) (2024) | M,P | L | World-state probing from move data. |
| [Reasoning Through Chess](https://openreview.net/pdf/6eab15d23fe9e86a89f077f4815214c93a33d198.pdf) | S,Rw | L | Best-move vs multi-move supervision; confirm exact paper/version and claims. |
| [Stratagem](https://aclanthology.org/2026.acl-long.897/) ([preprint](https://arxiv.org/abs/2604.17696), 2026) | Rw | R | Transfer-aware game trajectories and adaptive rewards improve cross-domain benchmarks in reported experiments; reward design matters. |
| [SynLogic](https://arxiv.org/abs/2505.19641) (2025) | Rw,S | L | Procedurally generated verifiable logic tasks and cross-domain mixture. |
| [Absolute Zero](https://arxiv.org/abs/2505.03335) (2025) | Rw | L | Self-proposed tasks with executable checks; pretrained base and environment constraints. |
| [AlphaZero](https://arxiv.org/abs/1712.01815) (2017/18) | Rw | L | Self-play with grounded game outcomes; game strength is not broad language transfer. |
| [MuZero](https://arxiv.org/abs/1911.08265) (2019/20) | Rw | L | Learned dynamics, reward and planning. |
| [Gato](https://arxiv.org/abs/2205.06175) (2022) | P,S | L | Diverse decision trajectories and shared tokenization. |

## D. Mathematics, code and formal proof

| Source | Stage | Status | What to extract / boundary |
| --- | --- | --- | --- |
| [DeepSeek-Prover](https://arxiv.org/abs/2405.14333) (2024) | S | L | Kernel-verified synthetic theorem/proof generation. |
| [Self-play Theorem Provers](https://proceedings.mlr.press/v267/dong25h.html) (2025) | S,Rw | L | Curriculum around the prover's ability frontier. |
| [MIND](https://proceedings.iclr.cc/paper_files/paper/2025/hash/abbbb25cddb2c2cd08714e6bfa2f0634-Abstract-Conference.html) (2025) | P | L | Mathematical dialogues and knowledge levels. |
| [MathCoder2](https://proceedings.iclr.cc/paper_files/paper/2025/hash/bea94fe9c5573e74294657f692069d89-Abstract-Conference.html) (2025) | P,S | L | Natural-language steps paired with executable code. |
| [Rewriting Pre-Training Data Boosts LLM Performance in Math and Code / SwallowMath and SwallowCode](https://arxiv.org/abs/2505.02881) (2025) | P | R | Fixed-budget continued training on rewritten, cleaned math/code; 8B setting, not 1B. |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024) | P,Rw | L | Math-source selection and mixtures. |
| [LeanDojo](https://arxiv.org/abs/2306.15626) (2023) | S,E | L | Proof-state extraction and premise retrieval; keep dependency groups separate. |
| [FunSearch](https://doi.org/10.1038/s41586-023-06924-6) (2023) | E | L | Executable scoring of discovered programs; useful model of research episodes. |

## E. Selection, curriculum, and data mixing

| Source | Stage | Status | What to extract / boundary |
| --- | --- | --- | --- |
| [Rho-1: Not All Tokens Are What You Need](https://papers.nips.cc/paper_files/paper/2024/hash/3322a9a72a1707de14badd5e552ff466-Abstract-Conference.html) (2024) | P,T | L | Selective token loss using a reference; 1B/7B math setting. |
| [RegMix](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html) (2025) | P,T | L | Cheap proxy models predict data mixture performance. |
| [Data Difficulty and the Generalization–Extrapolation Tradeoff](https://proceedings.mlr.press/v306/liu26m.html) (2026) | S,T | R | In fixed-budget SFT, preferred difficulty depends on dataset size; larger datasets support harder examples. |
| [LESS](https://arxiv.org/abs/2402.04333) (2024) | S,T | L | Gradient alignment for influential instruction selection; subset success is task-specific. |
| [DoReMi](https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html) (2023) | P,T | L | Proxy-driven domain weights. |
| [Data Mixing Laws](https://arxiv.org/abs/2403.16952) (2024) | P,T | L | Empirical mixture-response surfaces. |
| [DataComp-LM](https://machinelearning.apple.com/research/datacomp-lm-search) (2024) | P,E | L | Controlled pretraining data comparisons across sizes. |
| [Chinchilla](https://arxiv.org/abs/2203.15556) (2022) | P,T | L | Compute/token allocation baseline; recurrence changes compute accounting. |

## F. Agents, evals and research taste

| Source | Stage | Status | What to extract / boundary |
| --- | --- | --- | --- |
| [Toolformer](https://arxiv.org/abs/2302.04761) | S | L | Tool selection and integration of tool results. |
| [Agent-FLAN](https://arxiv.org/abs/2403.12881) | S | L | Decomposed agent capabilities and negative examples. |
| [ScienceAgentBench](https://arxiv.org/abs/2410.05080) | E | L | Data-driven scientific tasks and executable artifacts. |
| [CORE-Bench](https://arxiv.org/abs/2409.11363) | E | L | Computational reproducibility. |
| [MLGym](https://github.com/facebookresearch/MLGym) | E | L | ML research optimization and experiment design. |
| [DiscoveryWorld](https://arxiv.org/abs/2406.06769) | E | L | Interactive scientific discovery and hypothesis testing. |
| [LAB-Bench](https://arxiv.org/abs/2407.10362) | E | L | Scientific knowledge and research skills. |
| [LifeSciBench](https://openai.com/index/introducing-life-sci-bench/) | E | L | Life sciences research evaluation; confirm access and terms. |
| 2026 contamination review (55 studies, cited in prior review; canonical reference unresolved) | E | L | Exact, syntactic, semantic and task-level overlap are separate risks. Do not cite the study count until the source is identified. |

Benchmarks are evaluation-design leads; public answers and held-out task families must not enter training. Prefer newly generated analogues with reserved rule families, and report overlap audits. Private evaluation seeds remain outside the public repository.

## Reading priority for Aleph

1. Procedural Pretraining
2. Rho-1
3. FinePhrase
4. OpenThoughts
5. Stratagem
6. Thinking Augmented Pre-training
7. Revisiting Complete Reasoning Traces
8. RegMix
9. LESS
10. Data Mixing Laws

Priority means relevance and potential decision impact for the research program, not a cross-paper effect-size ranking. Recheck L entries against original papers before use.
