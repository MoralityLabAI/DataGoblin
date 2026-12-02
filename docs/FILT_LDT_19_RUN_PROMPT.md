# FILT-LDT-19 runner prompt — paired Baby Goblin comparison

Start from the FILT-LDT-18 freeze on DataGoblin PR #269. Use the operator's private handoff for paths and digest pins. Keep raw receipts, row identifiers, proof histories, token schedules, weights, credentials and confirmation configurations in operator custody. Publish aggregate counts and measurements only.

## 1. Verify the frozen evidence

Run the following offline on CPU, using the checkout and line endings from the original freeze. Supply the freeze SHA-256 from the separately held operator receipt. A new digest calculated from a suspect file cannot authenticate that file.

```text
python -m datagoblin.ldt.recovery_gym verify --directory <private-freeze-directory> --freeze-sha <operator-pin>
```

To reproduce the freeze, use a fresh private output directory, the original approved custody pin, the qualified FILT-LDT-16 summary pin, the strict admitted-file pin, and the pinned local Baby Goblin tokenizer. Use Python with the repository and its src directory on PYTHONPATH and the tokenizers version in the `ldt-freeze` optional dependency. Reserve 1 GiB through the existing CPU resource wrapper. This command only reads train configurations.

```text
python -m vramorama.ramcap --limit 1G --reserve -- python -m datagoblin.ldt.recovery_gym prepare --custody <manifest> --custody-sha <operator-pin> --baseline <FILT-17-live-audit-directory> --summary-sha <qualified-audit-pin> --admitted-sha <strict-admitted-pin> --tokenizer <local-tokenizer.json> --out <fresh-private-directory>
```

Require exact agreement with the original private pool, six schedule digests, historical strict exports and terminal comparisons. The eight independently replayed outcomes were seven verified and one abstention. Strict replay admitted five trajectories and rejected two receipts with failed calls. Both rejected receipts came from prospective challenges that deliberately requested an invalid first cover. One history also contained a verifier-rejected conformance hypothesis. Recovery admits only the later accepted action in each history. The original 20 candidates and both repair actions are pending independent training approval. [Scrubbed FILT-LDT-18 results](receipts/filt_ldt_18_recovery_aggregate.json)

## 2. Obtain independent training approval

Before loading a model for fitting, obtain a separate operator-local approval from the independent training approver. It must bind this freeze digest, reviewed training rights for the pool, both policies, all three paired seeds, the checkpoint and tokenizer hashes, the permitted CPU runner and resource budget. Verify the complete 64/32/32 custody inventory again using the hosted-custody validator. Check the native checkpoint bytes against the published pin, the 10-block two-pass recurrence and the runtime's ability to execute the specified dense float32 CPU updates under a hard resource cap. The 1 GiB replay cap covers preparation only. Record the actual approved fit cap, runner revision and dependency versions. Keep all 32 confirmation configurations sealed. Prior capture approval covers historical training-root investigation only. If a prerequisite fails, save the reason and finish at the verified freeze.

## 3. Run the paired comparison after approval

Start every fit from the same native Baby Goblin checkpoint and a fresh AdamW optimizer. Use seeds 17, 29 and 43. For each seed, run both materialized schedules in file order. Uniform selection samples 16 distinct rows from the 22-row pool. Filtration cycles through roots and prioritizes verified hypothesis repairs, corrected arguments, verified trajectories and acquisition actions. Both arms use the same seeded presentation rule. The freeze records overlap and composition per pair.

Use the private pretokenized inputs and next-token labels exactly. Each of 16 updates consumes a single dense 1,024-position sequence. Each arm and seed processes 9,399 real input tokens, 16,384 dense positions and 256 scored targets. The schedule retains the complete chosen action and as much preceding context as the matched budgets permit. Some histories are truncated on the left. Labels cover 16 evenly spaced positions of the assistant action; labels already predict the next token. Use one unshifted cross-entropy operation on those logits, ignoring -100 labels. Right padding follows every real sequence. Preserve causal masking, consecutive positions starting at zero and the full fixed-size graph. Do not unpad or use a variable-length attention kernel. Use the optimizer, clipping and precision in the aggregate. Set dropout to zero and CPU math to one thread. Record per-update checksums, token totals, native forward/backward counts, CPU time, peak RAM and any cap hit. Treat a partial fit as incomplete. Resume only from a bound optimizer/checkpoint/step receipt with matching schedule and RNG state.

## 4. Evaluate on development roots and retain negative outcomes

Use all 32 development roots under separate evaluation custody. Freeze the approved development rendering and runner revision before the first fit. Use the same greedy raw-completion decoder, native action protocol, per-task budgets and independent local verifier for the original checkpoint and both fitted arms. Require identical starting environments by root. Run each investigation once per model and root. Count invalid calls, abstentions, exhausted budgets and incomplete runs. Count a verified terminal proof as success; every other terminal outcome scores zero. A missing arm or incomplete evaluation blocks a completed comparison.

Report the verified-root count and denominator per arm and seed, paired wins, losses and ties, abstention counts, invalid actions, membership and symbol costs. Calculate the primary filtration-minus-uniform verified-rate difference by averaging the paired seed differences per root and then averaging over the 32 roots. Use a paired root bootstrap with 10,000 resamples and seed 1901 for the 95% percentile interval, carrying all seeds and both arms together. Report the original checkpoint as a reference. Report null or negative results and all resource failures. Keep confirmation and promotion behind separate operator decisions.
